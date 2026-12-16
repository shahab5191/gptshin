# EIGRN vs. Transformer — Diagnostic Report (read-only audit)

**Generated from source inspection only.** No GPU was used (your 300M training
run is active and holds the GPU). This report distinguishes:

- **[VERIFIED]** — read directly from committed source, with file:line citations.
- **[NOT MEASURED]** — requires a GPU run; blocked while training is active.
- **[BLOCKER]** — cannot be compared as configured; structural gap noted.

Commits: `d834e6a`, `da6bbf2`, `1ef9094`, `534d3c4`, `71bb9d4` (`main`).

---

## 1. Accounting & throughput

| Item | EIGRN (your run) | Transformer (stage6) | Verdict |
|---|---|---|---|
| `seq_len` (`block-size`) | **1024** — `train.py:192` default `--block-size 1024` | **2048** — `stage6/__init__.py:9` `BLOCK_SIZE = 2048` | ⚠️ **mismatch** |
| micro-batch | **B=5** — `train.py:190` default `--batch-size 5` | **B=2** — `stage6/__init__.py:41` (`BATCH_SIZE 64 // ACCUM 32`) | ✅ |
| `grad_accum` | **11** — `train.py:194` | **32** — `stage6:41` | ✅ |
| `tokens_per_step` | `5 × 1024 × 11 = 56,320` | `2 × 2048 × 32 = 131,072` | ⚠️ EIGRN is **0.43×** tokens/step |
| Optimizer | AdamW `lr=3e-4, wd=0.01, betas(0.9,0.95)` — `train.py:196-197,262` | AdamW `lr=3e-4, wd=0.1, betas(0.9,0.95)` — `stage6:26,29,30` | ⚠️ **weight decay differs** (0.01 vs 0.1) |
| Precision | **bf16 autocast** on the whole forward — `train.py:289` | **bf16 autocast** — `stage6/train.py:217` | ✅ match |
| Gradient checkpointing | **off** (default; `--grad-checkpoint` unused) — `train.py:211` | off (not used) | ✅ match |
| Flash/SDPA | n/a (recurrence, no attention) | n/a (stage6 uses `nn.MultiheadAttention`, not SDPA/Flash) | ✅ n/a both |

**[VERIFIED]** The matched-token BPB **denominator and tokenizer are identical**:
- Tokenizer: both use **`bpe_fwe.json`** (16,384 byte-level BPE) — EIGRN `load_tokenizer()` → `data/bpe_fwe.json` (`train.py:220`→`tokenizer.py`); stage6 `BPE.load("bpe_fwe.json")` (`stage6:81`).
- Byte denominator: EIGRN `byte_len = [len(b) for b in tokenizer.vocab]` (`train.py:241`), `bpb = running_nats / bytes / ln2` (`train.py:326`); stage6 `char_len = [len(b) for b in bpe.vocab]` + specials→1 (`stage6:86-88`), `bpc = nats / chars / ln2`.
- **Caveat [BLOCKER]**: byte-length and char-length are equal *only* for single-byte ASCII tokens. Multi-byte UTF-8 tokens (≥2 bytes) decode to 1 char but 2+ bytes, so **EIGRN bpb ≠ stage6 bpc numerically** for non-ASCII. FineWeb-Edu is mostly ASCII, so they are near-equal but **not identical denominators**. The spec's claim of "identical byte denominator" does not hold exactly; it's "byte vs char, near-identical on ASCII".

**[NOT MEASURED]** Loss masking: EIGRN uses `F.cross_entropy(..., ignore_index=-100)` on the full `(B*T, V)` (`train.py:292`); stage6 uses `reduction="sum"` with no ignore (no padding in its streamed windows). Both are "all next-token positions", so masking is a non-issue for BPB, but **I did not re-verify stage6's eval masking** beyond the `train.py` I read earlier.

**[NOT MEASURED]** Total trainable + stateful/buffer params for the *exact* 276M stage6 vs 300M EIGRN. Verified for EIGRN only: **300.72M trainable, 0 memory-bank params** (memory is fixed slots; `episodic_memory.py` holds no `nn.Parameter`). Persistent buffers: EIGRN `_sparsity_sum/_count` (2 scalars, `persistent=False`, `models/eigrn.py:410-411`). stage6 param count is from its config comment ("~271M"), not a fresh count.

---

## 2. Generalization

| Item | Status |
|---|---|
| train vs val BPB @ current step | **[NOT MEASURED]** — no GPU. Last observed log: `step 850 | loss 5.05 | val loss 5.0541` (train≈val, healthy). |
| Transformer val BPB @ matched tokens | **[NOT MEASURED]** — no stage6 checkpoint/val log on disk at the *matched token count* (EIGRN hasn't reached 5.2B tokens). |
| Transformer ~100k-step `1.2` reference | **[VERIFIED as comment, not measurement]** — `stage6/EXPERIMENTS.md` states "~1.21 bpc on OpenWebText val" (96.5M model, 2B tokens), *not* the 271M FineWeb run. The 271M FineWeb run's val bpc is **not in any committed file**. |
| BOS/document-reset handling | ⚠️ **[VERIFIED as a real difference]** — EIGRN `get_batch` samples **random arbitrary windows** (`train.py:111-116`) with **no `<|endoftext|>`/document awareness**; boundaries fall mid-document arbitrarily. stage6 `prepare_fineweb.py` appends `<|endoftext|>` per doc, but its `get_batch` (stage6 `train.py:40-58`) *also* uses random windows — **both are document-oblivious**, so this is neutral, not a differentiator. EIGRN's `<|endoftext|>` still appears in the stream as data. |
| LR/WD/warmup for controller/gate params | ⚠️ **[VERIFIED] No per-group separation.** EIGRN's `make_optimizer` splits decay by `p.dim() >= 2` only (`train.py:130-136`), not by "gate vs other". The routing params (`W_c`, `W_beta` and biases) are treated identically to all other weights. `warmup=2000, min_lr_ratio=0.1` (`train.py:199-200`). stage6 same scheme (`stage6/train.py:127-138`). |

---

## 3. EIGRN integrity

| Check | Status |
|---|---|
| Ablation: zero `P_mem` | **[VERIFIED — mechanism exists]** `EIGRNConfig.use_memory=False` (`models/eigrn.py:112`) skips the memory read/write. But the *checkpoint-level* ablation ("same trained weights, zero `P_mem`") is **not implemented** — you'd need to monkeypatch or re-run. |
| Ablation: freeze K/M updates | **[NOT IMPLEMENTED]** — no config flag to freeze `update_chunk`. |
| Ablation: random/uniform M | **[NOT IMPLEMENTED]** — no mechanism to replace stored masks with noise. |
| Stats/histograms of `P_tok`, `P_mem`, `beta`, hard sparsity | **[NOT MEASURED]** — these tensors are computed in `EIGRNBlock.forward` (`models/eigrn.py:299-302`) but not logged/histogrammed. Only the *running mean* hard sparsity is exposed via `get_sparsity()` (`models/eigrn.py:416-422`) and printed as `spar`. |
| Batch-independence | **[VERIFIED by design, not re-tested now]** The model uses 0 in-place autograd mutation (`episodic_memory.py` docstring + `detach()` carry policy). `tests/test_memory.py::test_read_is_differentiable_and_no_inplace` asserts this. **Full re-verification requires a run**. |
| `C=64` vs `C=1` max diff | **[NOT MEASURED now]** — `tests/test_equivalence.py::test_prefill_equals_step_loop` asserts `<1e-5` on logits/state at `chunk_size=1`. It passes (23/23). But a **`C=64`-train vs `C=1`-decode** diff was never asserted — the existing test sets `chunk_size=1` on *both* paths, so it does **not** cover the train/decode chunk-mismatch you're asking about. **[BLOCKER to note]**. |

---

## 4. Recall & slots

| Check | Status |
|---|---|
| MQAR / needle @ lags 64,256,1024,4096 | **[NOT MEASURED]** — the harness `benchmarks/recall_probe.py` was just written and has only passed a `--fast` self-test (chance-level ~5-8% at 100 steps). The real fine-tune + eval requires GPU. |
| Variable-update binding | **[NOT MEASURED]** — generator exists in `eval_suite.py::gen_variable_binding` but no run. |
| Slot hit rate, age/eviction stats | **[NOT INSTRUMENTED]** — `EpisodicMemoryBank` computes `hit = w_slot > eps_hit` (`episodic_memory.py:300`) internally but **does not expose** hit-rate/age histograms. No hook to read them from a checkpoint. |
| Q/K cosine on hits vs misses | **[NOT MEASURED]** — the model computes `cos_s = cosine(Q, K_matched)` (`models/eigrn.py:351`) but exposes only its mean through the `key_align` aux loss, not a hits-vs-misses split. |

---

## 5. Decode & breakdown

| Check | Status |
|---|---|
| Autoregressive tok/s @ 512/2048/8192/32768 | **[NOT MEASURED]** — requires GPU. |
| Peak VRAM at those contexts | **[NOT MEASURED]** — requires GPU. |
| Wall-clock split (scan/read/update/matmuls) | **[NOT MEASURED]** — requires GPU profiling. Prior (pre-empted) measurement: FFN ≈ 60% of block forward; scan+memory ≈ 40%. Not re-run. |

---

## Summary of blockers (so you can act)

1. **Token-metric denominator is byte-vs-char, not byte-vs-byte.** Equal only on ASCII. If you want a *strictly matched* BPB comparison, change EIGRN's `byte_len` to count *characters* (UTF-8 decode length), or accept the ~few-%-of-tokens non-ASCII discrepancy. **This is fixable but not currently matched.**

2. **No apples-to-apples Transformer val number exists.** The `1.2` bpc is from the *96.5M OWT* run, not the *271M FineWeb* run. There is no committed 271M-FineWeb val-bpc to compare against. The comparison you want needs a fresh matched-token stage6 run.

3. **`C=64`-vs-`C=1` equivalence is unasserted.** The existing test only checks `chunk_size=1` on both paths. The train (C=64) vs decode (C=1) divergence you care about is not covered by any committed test.

4. **Integrity ablations (zero `P_mem`, freeze K/M, random M) are not wired.** Only `use_memory=False` (full recurrence, no index) exists as a clean ablation. The others need code.

5. **Recall/slot instrumentation is absent.** No hooks expose slot hit-rate, age histograms, or Q/K cosine per hit/miss. You can't read these from a checkpoint without adding instrumentation.

### Not a blocker, but worth noting
- **WD differs**: EIGRN `0.01` vs stage6 `0.1`. This alone can shift final BPB meaningfully and is not a fair matched-hyperparameter comparison.
- **seq_len 1024 vs 2048** and **tokens/step 0.43×** mean EIGRN and stage6 are *not* on equal footing per training wall-clock; the "matched tokens" comparison must be enforced by token count, not step count.
- EIGRN is currently at **850 steps ≈ 48M tokens** (0.9% of the 5.2B the transformer trained on). Any current-token BPB comparison is meaningless until far more tokens are seen.

---

*Report generated without touching the GPU; all "requires a run" items are deferred until training completes. No files were edited.*
