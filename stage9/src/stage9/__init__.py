"""Stage 9: EIGRN-Human (m5) performance & math optimization stage.

Copied from ``eigrn/`` (EIGRN: Episodic-Indexed Gated Recurrent Network).
Default model here is the benchmarked ``m5_eigrn_human`` configuration.
"""

from .tokenizer import load_tokenizer, BPE
from .models.eigrn import EIGRN, EIGRNConfig, LayerState
from .config import (
    EIGRN_HUMAN_CFG,
    EIGRN_HUMAN_FLAGS,
    eigrn_human_config,
    make_eigrn_human,
)

__all__ = [
    "EIGRN",
    "EIGRNConfig",
    "LayerState",
    "BPE",
    "load_tokenizer",
    "EIGRN_HUMAN_CFG",
    "EIGRN_HUMAN_FLAGS",
    "eigrn_human_config",
    "make_eigrn_human",
]
