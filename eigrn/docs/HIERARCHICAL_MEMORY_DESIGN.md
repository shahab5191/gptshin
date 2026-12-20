# Hierarchical / Multi-Timescale Episodic Memory for EIGRN

## Design Document

*Status: proposal (pre-implementation). No code written yet.*

---

## 1. The Idea (one paragraph)

EIGRN already has a **fast episodic memory** that extracts *immediate surprise* — at each
chunk, it detects "is this token novel relative to my current memory?" and stores (or
reinforces) accordingly. This document proposes adding a **second, larger, slower memory**
that extracts *surprise over the fast memory* — that is, it watches the stream of the fast
memory's consolidation events and detects **higher-order regularities** ("is this *pattern
of surprises* itself novel?"). This lets the model consolidate short-lived, high-resolution
experience into durable, coarser long-term knowledge — a form of **learning over time** that
mimics how biological brains separate fast and slow learning.

The key intuition: **surprise is recursive.** The fast memory produces a stream of
"surprised / not-surprised" events; the slow memory runs the *same* surprise-detection
primitive on that stream, one level up.

---

## 2. Why This Maps to Something Real

### 2.1 Complementary Learning Systems (neuroscience)

The brain has two distinct memory systems that this proposal directly mirrors:

| System | Stores | Speed | Resolution | Role |
|---|---|---|---|---|
| **Hippocampus** (fast) | episodic, one-shot | fast, within-trial | high, specific | capture *this* experience now |
| **Neocortex** (slow) | semantic, consolidated | slow, over experience | low, general | distill *what recurs* over time |

The neocortex consolidates the hippocampus's content gradually — a **two-timescale** loop.
This is the most direct neuroscientific grounding of the "fast short-term + slow long-term"
design.

### 2.2 Predictive coding (computational)

Predictive-coding accounts of the cortex stack surprise signals **hierarchically**: each
level predicts the level below it and propagates only the **residual surprise** upward. EIGRN
already computes `surprise = 1 − max softmax(match)` as its novelty signal (the "prediction
error" motif). This proposal is simply **adding the next level of the hierarchy**: the slow
memory's input is the fast memory's *residual surprise*, not raw tokens.

### 2.3 Chunking (human learning)

Humans group low-level events into **chunks**, then treat chunks as units — and can be
surprised at the *chunk* level. Expertise is precisely the consolidation of procedural detail
into increasingly coarse, automatic units. The slow memory's "operate on summaries of
chunks" is the same operation at a coarser grain.

---

## 3. The Concrete Mechanism

### 3.1 The existing fast memory (recap)

```
token stream ──► FAST MEMORY (N=128 slots, updated every chunk)
                  · write: novelty-gated (surprise > τ) top-k
                  · read: content-addressable (q @ K^T), returns P_mem (routing)
                  · evict: LRU (least-recently-used)
```

`surprise` is computed per token; the single most-surprising token per chunk (or top-k, in the
human-like variant) is consolidated into a slot.

### 3.2 The proposed slow memory

The slow memory is **the same primitive, composed at a different scale and rate**:

```
fast memory  ──every K chunks──►  SLOW MEMORY (N_big slots, e.g. 512–2048)
   │                                   · input: a SUMMARY of the fast memory's
   │                                     recent consolidation (not raw tokens)
   │                                   · write: surprise over that summary
   │                                   · read: content-addressable, returns P_mem_slow
   │                                   · evict: LRU, but with much slower decay
   └──────────────────────────────────── ...
```

Concretely, the slow memory:

1. **Clicks every `K` chunks** (e.g., `K = 16`), not every chunk — a coarser timescale.
2. **Reads a summary** of the fast memory over the last `K` chunks — e.g., the
   surprise-weighted mean of the fast memory's key/mask signatures (a fixed-size vector),
   or a running average of `P_tok`/`P_mem`.
3. **Computes surprise over the slow slots** — "have I seen this *pattern of experience*
   before at this coarse grain?"
4. **Writes** the summary (if sufficiently surprising) into a slow slot, evicting the
   least-recently-used slow slot.
5. On **read**, the slow memory's retrieved signature produces a **second routing signal**
   `P_mem_slow`, which is added to the gate alongside the fast `P_mem` (via the same
   `beta`-blend or the additive co-activation).

### 3.3 Why "the same primitive, bigger and slower"

This is the crucial design simplification: the slow memory needs **no new architecture**.
It reuses:

- the content-addressable read (`q @ K^T`),
- the surprise computation (`1 − max softmax`),
- LRU eviction with age reset on hit,
- the routing-mask retrieval (`P_mem = W @ masks`).

The only differences are the **input** (summary-of-sums instead of raw token keys), the
**rate** (every K chunks), and the **capacity** (larger `N`).

---

## 4. What "Free Context Length" Does and Does Not Give Us

An honest accounting of the claim "we have effectively free context length":

| Claim | True? | Nuance |
|---|---|---|
| O(1) decode memory footprint | ✅ yes | fixed-size state, no KV cache |
| Retrieval of *compressed* long-horizon content | ✅ yes (with slow memory) | slow memory retains coarser, longer-horizon regularities |
| **Arbitrary / infinite** recall | ❌ no | recall is still bounded by `N` slots; LRU evicts |

The slow memory **extends the timescale of what's retained** — a short-term memory with
`N=128` slots consolidating into a long-term memory with `N_big` slots retains *coarser*
content over *much longer* horizons. But both are finite and lossy. The win is **retention
horizon and generalization**, not infinite memory.

---

## 5. The Open Design Questions (what we must decide)

These are the real decisions, and they are where the proposal gets concrete or stays vague:

### Q1. How does the slow memory *update*?

- **(a) Online incremental** — every K chunks, write the summary if surprising (simple,
  symmetric with fast memory, but can overwrite/forget).
- **(b) Offline consolidation (replay)** — like sleep; periodic, but not available during a
  single training/inference pass.
- **(c) Moving average (EMA)** — the slow store is an exponential moving average of the fast
  memory's content; never evicts, but blurs distinct events.

**Recommendation:** start with (a), because it's the most faithful to the fast memory's
mechanics and the simplest to ablate.

### Q2. What exactly is the "summary" that crosses from fast → slow?

- The surprise-weighted mean of recent `P_tok`/`P_mem` masks?
- The mean key `K` of recently-written fast slots?
- The distribution of surprise over the last K chunks (a low-dimensional statistic)?

**Recommendation:** the **surprise-weighted mean key+mask** of fast slots written in the last
K chunks — it's a fixed-size vector, cheap, and semantically "the character of recent
experience."

### Q3. Is the slow memory's retrieval *additive* or *selective*?

- Additive: `P = β·P_tok + (1−β)·P_mem + β_s·P_mem_slow` (three-way co-activation).
- Selective: slow memory *replaces* or gates the fast memory in long-horizon contexts.

**Recommendation:** additive, symmetric with the existing `beta`-blend / co-activation.

### Q4. Is the "learning over time" **within-sequence** or **across-training**?

This is the sharpest scientific question. Two distinct things could be meant by "learn over
time":

1. **Within a single sequence**: the model learns about the sequence's *statistical
   structure* as it reads it (e.g., a novel entity introduced early gets consolidated into
   slow memory and used consistently later). **This is what the slow memory adds.**
2. **Across training epochs**: (already happens via gradient descent.)

The proposal targets **(1)** — within-sequence consolidation of higher-order structure. This
is testable: does a model *with* the slow memory perform better on **long-range consistency**
tasks (e.g., keeping a character/entity's properties consistent over 32k+ tokens) than the
same model *without* it?

---

## 6. The Benchmark That Would Prove It Works

The m2/m3 comparison tests *whether the fast memory helps recall over 256–8192-token lags*.
The slow memory should be tested on something harder — tasks that require **coarse,
long-horizon consistency**, which a single fast memory with `N=128` slots physically cannot
retain:

1. **Long-range entity consistency** — introduce an entity with properties at position 0,
   query those properties at position 32k. A fast-only memory will have LRU-evicted the
   entity; a fast+slow memory should have consolidated it.

2. **Hierarchical recall** — a sequence with *nested* structure (sections → subsections →
   details); test whether the model recalls the *section-level* gist after a long gap,
   which requires coarse (slow) memory, not fine (fast) memory.

3. **Distribution-shift within a sequence** — the sequence changes topic/domain partway;
   test whether the model adapts faster because the slow memory recognizes "we're now in a
   new regime."

---

## 7. Proposed Implementation Plan (minimal, ablatable)

1. Add a `SlowMemoryBank` (or parametrize `EpisodicMemoryBank` with a `rate`/`capacity`) —
   same primitive, larger `N`, ticked every `K` chunks.
2. Add a `summarize_fast(mem)` helper producing a fixed-size summary of recent consolidation.
3. Add config flags: `slow_memory: bool`, `slow_n_slots`, `slow_every_k`, `slow_decay`.
4. Produce `P_mem_slow` on read, added into the gate (additive, symmetric with `P_mem`).
5. Ablate: `fast-only` (m2/m5) vs `fast+slow` (new config `m6_eigrn_slowmem`).
6. Benchmark on the long-horizon consistency tasks in §6, not just the 256–8192 recall.

All behind flags; default path untouched; same param-budget discipline as the existing
ablation suite.

---

## 8. Summary

> **The fast memory extracts immediate surprise; the slow memory extracts surprise over the
> fast memory itself.** Both use the *same* content-addressable + surprise + LRU primitive,
> composed at different scales and rates. This is Complementary Learning Systems, hierarchical
> predictive coding, and chunking — formalized as a two-timescale episodic memory. The
> falsifiable claim is that the slow layer measurably improves **long-horizon consistency**,
> tested on tasks a single fixed-size fast memory physically cannot pass.

**Next step:** agree on Q1–Q4, then implement behind a flag and ablate.
