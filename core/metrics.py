"""Metrics for causal interventions and Gate 0 evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from core.contracts import get_gate_0_threshold


def logit_diff(
    logits: torch.Tensor,
    clean_target_ids: torch.Tensor,
    corrupted_target_ids: torch.Tensor,
    pos: int = -1,
) -> torch.Tensor:
    """Compute per-prompt logit(clean_target) - logit(corrupted_target) at token position `pos`.

    Shapes:
        logits: [batch, seq, vocab]
        clean_target_ids: [batch]
        corrupted_target_ids: [batch]
        returns: [batch]
    """
    assert logits.ndim == 3, f"Expected logits [batch, seq, vocab], got {tuple(logits.shape)}"
    batch_size = logits.shape[0]
    assert clean_target_ids.shape == (batch_size,), (
        f"Expected clean_target_ids [{batch_size}], got {tuple(clean_target_ids.shape)}"
    )
    assert corrupted_target_ids.shape == (batch_size,), (
        f"Expected corrupted_target_ids [{batch_size}], got {tuple(corrupted_target_ids.shape)}"
    )

    pos_logits = logits[:, pos, :]  # shape: [batch, vocab]
    batch_idx = torch.arange(batch_size, device=logits.device)  # shape: [batch]
    clean_vals = pos_logits[batch_idx, clean_target_ids.to(logits.device)]  # shape: [batch]
    corrupted_vals = pos_logits[batch_idx, corrupted_target_ids.to(logits.device)]  # shape: [batch]
    diff = clean_vals - corrupted_vals  # shape: [batch]
    return diff


def normalized_recovery(intervened: float, corrupted: float, clean: float) -> float:
    """Share of clean-to-corrupted gap recovered: (intervened - corrupted) / (clean - corrupted)."""
    denom = clean - corrupted
    if abs(denom) < 1e-8:
        return 0.0
    return (intervened - corrupted) / denom


@dataclass(frozen=True)
class Gate0Summary:
    passed: bool
    correct_sign_count: int
    total_pairs: int
    correct_sign_fraction: float
    mean_clean_logit_diff: float
    mean_corrupted_logit_diff: float
    per_prompt: list[dict[str, float | bool | str]]


def evaluate_gate_0(
    clean_logit_diffs: torch.Tensor,
    corrupted_logit_diffs: torch.Tensor,
    pair_ids: list[str],
) -> Gate0Summary:
    """Evaluate Gate 0: clean logit diff > 0 and corrupted logit diff < 0 on >= 90% of pairs.

    Shapes:
        clean_logit_diffs: [batch]
        corrupted_logit_diffs: [batch]
    """
    assert clean_logit_diffs.ndim == 1
    assert corrupted_logit_diffs.shape == clean_logit_diffs.shape
    n = int(clean_logit_diffs.shape[0])
    assert len(pair_ids) == n and n > 0

    per_prompt: list[dict[str, float | bool | str]] = []
    correct_count = 0
    for i in range(n):
        c_val = float(clean_logit_diffs[i].item())
        x_val = float(corrupted_logit_diffs[i].item())
        ok = (c_val > 0.0) and (x_val < 0.0)
        if ok:
            correct_count += 1
        per_prompt.append(
            {
                "pair_id": pair_ids[i],
                "clean_logit_diff": c_val,
                "corrupted_logit_diff": x_val,
                "correct_sign": ok,
            }
        )

    frac = correct_count / n
    threshold = get_gate_0_threshold()
    return Gate0Summary(
        passed=frac >= threshold,
        correct_sign_count=correct_count,
        total_pairs=n,
        correct_sign_fraction=frac,
        mean_clean_logit_diff=float(clean_logit_diffs.mean().item()),
        mean_corrupted_logit_diff=float(corrupted_logit_diffs.mean().item()),
        per_prompt=per_prompt,
    )
