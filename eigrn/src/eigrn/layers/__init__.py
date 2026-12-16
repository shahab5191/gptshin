"""Layer components for EIGRN.

Exposes the episodic-index memory components implemented by Agents 1 & 2 so
that the higher-level model code (Agent 3) and external consumers can import
them from a single stable namespace.
"""

from .episodic_memory import CircuitController, EpisodicMemoryBank, MemoryState

__all__ = ["MemoryState", "EpisodicMemoryBank", "CircuitController"]
