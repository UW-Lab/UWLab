# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sliding-window success rates per reset-bank slot."""

from __future__ import annotations

import torch


class SuccessMonitor:
    """Circular-buffer per-slot success EMA (uniform window, not exponential).

    The monitor writes ``success_buf.sum(dim=1) / max(size, 1)`` into the
    caller-provided ``success_rate`` tensor after each :meth:`success_update`
    call so consumers (Beta sampler, curriculum) read a fresh value without
    any extra copy.
    """

    def __init__(
        self,
        num_slots: int,
        history_len: int,
        device: torch.device | str,
        success_rate: torch.Tensor,
    ):
        """Args:
        num_slots: Number of slots (e.g. ``buffer_size`` of the reset accumulator).
        history_len: Sliding window length per slot, in episode samples.
        device: Device for the internal circular buffer + counters.
        success_rate: Caller-owned ``(num_slots,)`` tensor the monitor writes
            running per-slot success fractions into on each update.
        """
        self.num_slots = int(num_slots)
        self.history_len = int(history_len)
        self.device = device
        self.success_rate = success_rate
        self.success_buf = torch.zeros((self.num_slots, self.history_len), device=device)
        self.success_pointer = torch.zeros(self.num_slots, device=device, dtype=torch.int32)
        self.success_size = torch.zeros(self.num_slots, device=device, dtype=torch.int32)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Window contents, for checkpoints."""
        return {
            "buf": self.success_buf.to(torch.bool).cpu(),
            "pointer": self.success_pointer.cpu().clone(),
            "size": self.success_size.cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore windows saved by :meth:`state_dict`."""
        self.success_buf.copy_(state["buf"].to(self.success_buf))
        self.success_pointer.copy_(state["pointer"].to(self.success_pointer))
        self.success_size.copy_(state["size"].to(self.success_size))

    def success_update(self, ids_all: torch.Tensor, success_mask: torch.Tensor) -> None:
        """Record a batch of (slot_id, success_bool) samples.

        Args:
            ids_all: Shape ``(K,)`` int slot indices. Duplicates allowed — they
                appear as multiple sequential writes into the same slot's
                circular buffer.
            success_mask: Shape ``(K,)`` float (0 or 1) per-sample outcome.
        """
        unique_indices, inv, counts = torch.unique(ids_all, return_inverse=True, return_counts=True)
        counts_clamped = counts.clamp(max=self.history_len).to(dtype=self.success_pointer.dtype)

        ptrs = self.success_pointer[unique_indices]
        values = (success_mask[torch.argsort(inv)]).to(device=self.device, dtype=self.success_buf.dtype)
        values_splits = torch.split(values, counts.tolist())
        clamped_values = torch.cat([grp[-n:] for grp, n in zip(values_splits, counts_clamped.tolist())])
        state_indices = torch.repeat_interleave(unique_indices, counts_clamped)
        buf_indices = torch.cat([
            torch.arange(start, start + n, dtype=torch.int64, device=self.device) % self.history_len
            for start, n in zip(ptrs.tolist(), counts_clamped.tolist())
        ])

        self.success_buf.index_put_((state_indices, buf_indices), clamped_values)

        self.success_pointer.index_add_(0, unique_indices, counts_clamped)
        self.success_pointer.remainder_(self.history_len)

        self.success_size.index_add_(0, unique_indices, counts_clamped)
        self.success_size.clamp_(max=self.history_len)
        seen = self.success_size > 0
        self.success_rate[seen] = self.success_buf[seen].sum(dim=1) / self.success_size[seen].to(self.success_buf.dtype)
