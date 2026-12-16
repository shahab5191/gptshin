# EIGRN

Episodic-Indexed Gated Recurrent Network — a sequence model that replaces
`O(T^2)` self-attention with three decoupled mechanisms:

1. **Stateful linear/gated recurrence** (`h_t = A ⊙ h_{t-1} + (1-A) ⊙ U_t`)
   computed via an exact, differentiable parallel prefix scan
   (`eigrn.ops.associative_scan`).
2. **Dynamic sub-circuit controller** producing sparse/binary routing masks
   over feature *blocks* (activation masking, never weight mutation).
3. **Episodic activation-index memory** — a fixed-slot associative key→mask
   store that retrieves/reinforces historical routing signatures and decays
   over time (`eigrn.layers.episodic_memory`).

## Layout

```
eigrn/
├── src/eigrn/
│   ├── ops/associative_scan.py    # parallel prefix scan kernel
│   ├── layers/episodic_memory.py  # EpisodicMemoryBank + CircuitController
│   ├── models/eigrn.py            # EIGRNBlock + EIGRN + EIGRNConfig
│   └── tokenizer.py               # byte-level BPE (loads data/bpe_fwe.json)
├── data/bpe_fwe.json              # pre-trained 16,384-vocab BPE (FineWeb)
├── benchmarks/eval_suite.py       # synthetic diagnostic suite + baselines
├── tests/                         # scan / memory / equivalence tests
└── pyproject.toml
```

## Quick start

```python
from eigrn import EIGRN, EIGRNConfig, load_tokenizer

tok = load_tokenizer()                        # byte-level BPE, vocab 16,384
cfg = EIGRNConfig(vocab_size=tok.vocab_size)  # ~300M params by default
model = EIGRN(cfg)

logits, aux    = model.forward_train(ids, targets)  # chunk-parallel (C=64)
logits, states = model.prefill(ids)                  # -> (logits, [LayerState])
logits, states = model.step(token, states)           # single-token decode
```

## Training (FineWeb-Edu)

```bash
# 1. Download FineWeb-Edu (sample-10BT) parquet into data/fineweb_edu/sample/10BT
#    (or run `uv run eigrn-prepare-fineweb download` with `datasets` installed).

# 2. Encode it with the EIGRN tokenizer -> data/fwe_bpe_train.bin / _val.bin
uv run eigrn-prepare-fineweb encode 13

# 3. Train (default 300M config, defaults read data/fwe_bpe_*.bin)
uv run eigrn-train
```

## Default configuration (~300M params)

| Field | Value |
|---|---|
| vocab_size | 16,384 (byte-level BPE) |
| d_model | 1024 |
| g_blocks | 64 (block size 16) |
| n_layers | 19 |
| n_slots | 128 |
| d_k | 64 |
| top_r | 4 |
| gamma / tau | 0.95 / 0.5 |
| chunk_size | 64 |
| tie_embeddings | True (head shares the input embedding) |

Total parameters: **~300.7M** (tied; ~317M untied).

The output head is tied to the input embedding (stage7-style
`F.linear(norm(h), embed.weight)`), and the episodic memory itself carries
**zero parameters** (it is a fixed-slot state bank).

## Run tests

```bash
uv run python -m pytest tests/ -q
```
