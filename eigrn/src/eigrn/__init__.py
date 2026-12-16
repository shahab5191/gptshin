"""EIGRN: Episodic-Indexed Gated Recurrent Network.

A sequence model that replaces :math:`O(T^2)` self-attention with a
parallel-scanned gated recurrence, a dynamic sub-circuit routing controller,
and an episodic activation-index memory.

Public API::

    from eigrn import EIGRN, EIGRNConfig, load_tokenizer

    tok = load_tokenizer()                       # byte-level BPE, 16,384 vocab
    cfg = EIGRNConfig(vocab_size=tok.vocab_size) # ~300M params by default
    model = EIGRN(cfg)

    logits, aux    = model.forward_train(ids, targets)
    logits, states = model.prefill(ids)
    logits, states = model.step(token, states)
"""

from .tokenizer import load_tokenizer, BPE
from .models.eigrn import EIGRN, EIGRNConfig, LayerState

__all__ = [
    "EIGRN",
    "EIGRNConfig",
    "LayerState",
    "BPE",
    "load_tokenizer",
]
