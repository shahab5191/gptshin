"""Long-term episodic memory bank (consolidated from short-term memory).

A larger, much slower-decaying key/mask store with the same content-addressed
read semantics as :class:`EpisodicMemoryBank`.  It is written only by
``promote()``: short-term slots that survived long enough (persistence >=
threshold) are consolidated into this bank with a surprise-weighted priority.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .episodic_memory import MemoryState, _rms_norm

_EPS = 1e-6


class LongTermMemoryBank(nn.Module):
    def __init__(
        self,
        n_slots: int,
        d_k: int,
        g_blocks: int,
        read_threshold: float = 0.5,
        decay_per_chunk: float = 0.99,
        lambda_age: float = 0.0,
        merge_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_k = d_k
        self.g_blocks = g_blocks
        self.read_threshold = read_threshold
        self.decay_per_chunk = decay_per_chunk
        self.lambda_age = lambda_age
        self.merge_threshold = merge_threshold

    def init_state(self, batch_size: int, device: torch.device) -> MemoryState:
        keys = _rms_norm(torch.randn(batch_size, self.n_slots, self.d_k, device=device))
        masks = torch.zeros(batch_size, self.n_slots, self.g_blocks, device=device)
        ages = torch.arange(self.n_slots, device=device, dtype=torch.float32)
        ages = ages.expand(batch_size, -1).contiguous()
        return MemoryState(keys=keys, masks=masks, ages=ages, timestamps=None)

    def _logits(self, q: torch.Tensor, state: MemoryState) -> torch.Tensor:
        sim = torch.einsum("bcd,bnd->bcn", q, state.keys) / (self.d_k ** 0.5)
        if self.lambda_age != 0.0:
            sim = sim - self.lambda_age * state.ages[:, None, :]
        return sim

    def read_weights(self, logits: torch.Tensor) -> torch.Tensor:
        """Thresholded softmax; zero weights if no slot passes the threshold."""
        thr = self.read_threshold
        if thr is None:
            return torch.softmax(logits, dim=-1)
        masked = torch.where(
            logits >= thr, logits, torch.full_like(logits, float("-inf"))
        )
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        W = torch.softmax(safe, dim=-1)
        return W * any_on.to(W.dtype)

    def read_chunk(self, q: torch.Tensor, state: MemoryState):
        """Returns (logits, W, P_mem, surprise) for queries ``q`` (B,C,d_k)."""
        logits = self._logits(q, state)
        W = self.read_weights(logits)
        P_mem = torch.einsum("bcn,bng->bcg", W, state.masks)
        m = logits.max(dim=-1).values
        lse = torch.logsumexp(logits, dim=-1)
        surprise = 1.0 - torch.exp(m - lse)
        return logits, W, P_mem, surprise

    def update_chunk(
        self,
        cand_keys: torch.Tensor,
        cand_masks: torch.Tensor,
        weights: torch.Tensor,
        valid: torch.Tensor,
        state: MemoryState,
        W_read: torch.Tensor | None = None,
        K_in: torch.Tensor | None = None,
        mask_in: torch.Tensor | None = None,
        surprise_read: torch.Tensor | None = None,
        recon_eta: float = 0.0,
    ) -> MemoryState:
        """Decay, reconsolidate recalled slots, then consolidate new ones.

        When ``recon_eta > 0`` the slots read during this chunk (weights
        ``W_read`` over queries, confidence ``1 - surprise_read``) are updated
        toward the current chunk's key/mask content (``K_in`` / ``mask_in``):
        recalling a memory modifies it, and hit slots get their age reset.
        """
        # decay masks slowly and age all slots
        keys = state.keys
        # occupancy must be read from the pre-decay masks: empty slots (masks
        # all zero) have random keys that can still match a query, and must
        # never be "reconsolidated" into existence via recall attention.
        occ = (state.masks.abs().sum(dim=-1) > 1e-6).to(keys.dtype)  # (B,N)
        masks = state.masks * self.decay_per_chunk
        ages = state.ages + 1.0
        if (recon_eta > 0.0 and W_read is not None and K_in is not None
                and mask_in is not None and surprise_read is not None):
            conf = (1.0 - surprise_read).clamp(0.0, 1.0)  # (B,Cs)
            W_eff = W_read * occ.unsqueeze(1)  # only occupied hits modify
            dM = torch.einsum("bcn,bcg,bc->bng", W_eff, mask_in, conf)
            dK = torch.einsum("bcn,bcd,bc->bnd", W_eff, K_in, conf)
            keys = _rms_norm(keys + recon_eta * dK)
            masks = (masks + recon_eta * dM).clamp(0.0, 1.0)
            hit = W_eff.sum(dim=1) > 1e-3  # (B,N)
            ages = torch.where(hit, torch.zeros_like(ages), ages)
        B, K, _ = cand_keys.shape
        b_idx = torch.arange(B, device=keys.device)
        for j in range(K):
            ck = cand_keys[:, j]  # (B,d_k)
            cm = cand_masks[:, j].clamp(0.0, 1.0)  # (B,G)
            w = weights[:, j].clamp(0.0, 1.0)  # (B,)
            val = valid[:, j]  # (B,)
            sims = torch.einsum("bd,bnd->bn", ck, keys) / (self.d_k ** 0.5)
            best_idx = sims.argmax(dim=1)
            best_sim = sims.gather(1, best_idx[:, None]).squeeze(1)
            oldest = ages.argmax(dim=1)
            use_merge = best_sim > self.merge_threshold
            target = torch.where(use_merge, best_idx, oldest)
            tgt_key = keys[b_idx, target]
            tgt_mask = masks[b_idx, target]
            new_key = torch.where(
                use_merge[:, None],
                _rms_norm(tgt_key + w[:, None] * ck),
                _rms_norm(ck),
            )
            new_mask = torch.where(
                use_merge[:, None],
                (tgt_mask + w[:, None] * cm).clamp(0.0, 1.0),
                (w[:, None] * cm).clamp(0.0, 1.0),
            )
            app_key = torch.where(val[:, None], new_key, tgt_key)
            app_mask = torch.where(val[:, None], new_mask, tgt_mask)
            app_age = torch.where(val, torch.zeros_like(ages[b_idx, target]),
                                  ages[b_idx, target])
            keys = keys.index_put((b_idx, target), app_key.to(keys.dtype))
            masks = masks.index_put((b_idx, target), app_mask.to(masks.dtype))
            ages = ages.index_put((b_idx, target), app_age.to(ages.dtype))
        return MemoryState(keys=keys.detach(), masks=masks.detach(),
                           ages=ages.detach(), timestamps=None)

    def promote(
        self,
        cand_keys: torch.Tensor,   # (B,K,d_k)
        cand_masks: torch.Tensor,  # (B,K,G)
        weights: torch.Tensor,     # (B,K) in [0,1]
        valid: torch.Tensor,       # (B,K) bool
        state: MemoryState,
    ) -> MemoryState:
        """Consolidate candidate entries, merging similar slots or using LRU."""
        return self.update_chunk(cand_keys, cand_masks, weights, valid, state)
