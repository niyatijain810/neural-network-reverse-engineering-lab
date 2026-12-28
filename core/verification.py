"""M4 engine: path patching, 5-test circuit verification bar, T3 evaluation, and Markdown report export."""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from core.contracts import (
    collect_versions,
    get_verification_thresholds,
    utc_now_iso,
    write_run_manifest,
)
from core.metrics import logit_diff, normalized_recovery
from core.models import GroupedTokenizedBatch, LoadedModel, tokenize_pairs_grouped
from core.patching import ComponentSpec, is_valid_edge


def all_model_components(loaded: LoadedModel) -> list[ComponentSpec]:
    """Enumerate all attention heads and MLP layers in the model."""
    comps: list[ComponentSpec] = []
    for layer in range(loaded.n_layers):
        for head in range(loaded.n_heads):
            comps.append(ComponentSpec(layer=layer, kind="head", index=head))
        comps.append(ComponentSpec(layer=layer, kind="mlp"))
    return comps


def _cache_all_components(
    loaded: LoadedModel,
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run forward pass and cache all hook_z and hook_mlp_out tensors.

    Shapes:
        tokens: [batch, seq]
        logits: [batch, seq, vocab]
    """
    all_hooks = (
        {f"blocks.{l}.attn.hook_z" for l in range(loaded.n_layers)}
        | {f"blocks.{l}.hook_mlp_out" for l in range(loaded.n_layers)}
    )
    with torch.no_grad():
        logits, cache = loaded.model.run_with_cache(
            tokens.to(loaded.device),
            names_filter=lambda n: n in all_hooks,
        )
    return logits, {k: cache[k].detach() for k in all_hooks}


def _eval_circuit_subset_on_group(
    loaded: LoadedModel,
    clean_tokens: torch.Tensor,
    clean_target_ids: torch.Tensor,
    corrupted_target_ids: torch.Tensor,
    corrupted_cache: dict[str, torch.Tensor],
    ablate_components: Sequence[ComponentSpec],
) -> torch.Tensor:
    """Run clean_tokens while replacing `ablate_components` with their corrupted activations.

    Returns per-prompt logit_diff [batch].
    """
    by_hook: dict[str, list[ComponentSpec]] = {}
    for comp in ablate_components:
        by_hook.setdefault(comp.hook_name(), []).append(comp)

    fwd_hooks = []
    for hook_name, comps in by_hook.items():
        corr_act = corrupted_cache[hook_name]
        head_indices = [int(c.index) for c in comps if c.kind == "head" and c.index is not None]
        has_mlp = any(c.kind == "mlp" for c in comps)

        def _make_hook(
            _corr: torch.Tensor = corr_act,
            _heads: list[int] = head_indices,
            _mlp: bool = has_mlp,
        ):
            def _fn(act: torch.Tensor, hook: object) -> torch.Tensor:
                if _mlp:
                    # act shape: [batch, seq, d_model]
                    assert act.ndim == 3
                    return _corr.to(act.device)
                # act shape: [batch, seq, n_heads, d_head]
                assert act.ndim == 4
                patched = act.clone()
                if _heads:
                    h_idx = torch.tensor(_heads, dtype=torch.long, device=act.device)  # [k]
                    patched[:, :, h_idx, :] = _corr.to(act.device)[:, :, h_idx, :]
                return patched

            return _fn

        fwd_hooks.append((hook_name, _make_hook()))

    with torch.no_grad():
        logits = loaded.model.run_with_hooks(
            clean_tokens.to(loaded.device),
            fwd_hooks=fwd_hooks,
        )  # shape: [batch, seq, vocab]
    return logit_diff(logits, clean_target_ids, corrupted_target_ids).to("cpu")  # shape: [batch]


def _precompute_tier_caches(
    loaded: LoadedModel,
    grouped: GroupedTokenizedBatch,
) -> list[dict[str, Any]]:
    """Precompute clean and corrupted logits + component caches for every length bucket."""
    cached_groups: list[dict[str, Any]] = []
    for indices, sub_batch in grouped.groups:
        clean_logits, clean_cache = _cache_all_components(loaded, sub_batch.clean_tokens)
        corr_logits, corr_cache = _cache_all_components(loaded, sub_batch.corrupted_tokens)
        clean_ld = logit_diff(
            clean_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids
        ).to("cpu")  # [g]
        corr_ld = logit_diff(
            corr_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids
        ).to("cpu")  # [g]
        cached_groups.append(
            {
                "indices": indices,
                "batch": sub_batch,
                "clean_cache": clean_cache,
                "corr_cache": corr_cache,
                "clean_ld": clean_ld,
                "corr_ld": corr_ld,
            }
        )
    return cached_groups


def _evaluate_keep_set(
    loaded: LoadedModel,
    cached_groups: list[dict[str, Any]],
    total_pairs: int,
    all_comps: list[ComponentSpec],
    keep_set: set[ComponentSpec],
) -> tuple[float, torch.Tensor, float, float]:
    """Evaluate running ONLY `keep_set` on clean input (all other components replaced with corrupted).

    Returns (faithfulness_score, per_prompt_ld [N], clean_mean, corrupted_mean).
    """
    ablate_comps = [c for c in all_comps if c not in keep_set]
    per_prompt_ld = torch.zeros(total_pairs, dtype=torch.float32)  # [N]
    clean_all = torch.zeros(total_pairs, dtype=torch.float32)  # [N]
    corr_all = torch.zeros(total_pairs, dtype=torch.float32)  # [N]

    for g in cached_groups:
        idx_t = torch.tensor(g["indices"], dtype=torch.long)  # [g]
        clean_all[idx_t] = g["clean_ld"]
        corr_all[idx_t] = g["corr_ld"]
        ld = _eval_circuit_subset_on_group(
            loaded=loaded,
            clean_tokens=g["batch"].clean_tokens,
            clean_target_ids=g["batch"].clean_target_ids,
            corrupted_target_ids=g["batch"].corrupted_target_ids,
            corrupted_cache=g["corr_cache"],
            ablate_components=ablate_comps,
        )  # [g]
        per_prompt_ld[idx_t] = ld

    clean_mean = float(clean_all.mean().item())
    corr_mean = float(corr_all.mean().item())
    int_mean = float(per_prompt_ld.mean().item())
    score = normalized_recovery(int_mean, corr_mean, clean_mean)
    return score, per_prompt_ld, clean_mean, corr_mean


def trace_circuit_edges(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    components: Sequence[ComponentSpec],
) -> list[dict[str, Any]]:
    """Measure directed causal edge effects u -> v via path patching, respecting parallel/sequential topology.

    For each valid edge u -> v (checked with is_valid_edge):
      1. Patch u to clean while freezing all other components before v to corrupted; capture v's new activation.
      2. Patch ONLY v to that captured activation on the corrupted run and measure logit-diff delta.
    """
    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )
    cached_groups = _precompute_tier_caches(loaded, grouped)
    all_comps = all_model_components(loaded)

    edges: list[dict[str, Any]] = []
    for src in components:
        for dst in components:
            if src == dst or not is_valid_edge(loaded.spec, src, dst):
                continue

            delta_sum = 0.0
            for g in cached_groups:
                batch = g["batch"]
                n = int(batch.clean_tokens.shape[0])
                clean_cache = g["clean_cache"]
                corr_cache = g["corr_cache"]
                corr_ld = g["corr_ld"]

                # Step 1: run corrupted input with src=clean and all other earlier components=corrupted,
                # capturing dst activation.
                captured_dst: dict[str, torch.Tensor] = {}
                src_hook = src.hook_name()
                dst_hook = dst.hook_name()

                def _patch_src(act: torch.Tensor, hook: object, _src=src, _cc=clean_cache[src_hook]):
                    patched = act.clone()
                    if _src.kind == "head":
                        assert act.ndim == 4
                        patched[:, :, int(_src.index), :] = _cc.to(act.device)[:, :, int(_src.index), :]  # type: ignore[arg-type]
                    else:
                        assert act.ndim == 3
                        patched = _cc.to(act.device)
                    return patched

                def _cap_dst(act: torch.Tensor, hook: object):
                    captured_dst["val"] = act.detach().clone()
                    return act

                step1_hooks = [(src_hook, _patch_src), (dst_hook, _cap_dst)]
                # Freeze intermediate components strictly between src and dst to corrupted
                for mid in all_comps:
                    if mid in (src, dst):
                        continue
                    if is_valid_edge(loaded.spec, src, mid) and is_valid_edge(loaded.spec, mid, dst):
                        m_hook = mid.hook_name()
                        if m_hook == src_hook or m_hook == dst_hook:
                            continue

                        def _freeze_mid(act: torch.Tensor, hook: object, _mid=mid, _mc=corr_cache[m_hook]):
                            if _mid.kind == "mlp":
                                return _mc.to(act.device)
                            p = act.clone()
                            p[:, :, int(_mid.index), :] = _mc.to(act.device)[:, :, int(_mid.index), :]  # type: ignore[arg-type]
                            return p

                        step1_hooks.append((m_hook, _freeze_mid))

                with torch.no_grad():
                    _ = loaded.model.run_with_hooks(
                        batch.corrupted_tokens.to(loaded.device),
                        fwd_hooks=step1_hooks,
                    )
                    v_from_u = captured_dst["val"]

                    # Step 2: patch ONLY dst with v_from_u on corrupted run
                    def _patch_dst(act: torch.Tensor, hook: object, _dst=dst, _v=v_from_u):
                        if _dst.kind == "mlp":
                            return _v.to(act.device)
                        p = act.clone()
                        p[:, :, int(_dst.index), :] = _v.to(act.device)[:, :, int(_dst.index), :]  # type: ignore[arg-type]
                        return p

                    patched_logits = loaded.model.run_with_hooks(
                        batch.corrupted_tokens.to(loaded.device),
                        fwd_hooks=[(dst_hook, _patch_dst)],
                    )  # [g, seq, vocab]
                    patched_ld = logit_diff(
                        patched_logits, batch.clean_target_ids, batch.corrupted_target_ids
                    ).to("cpu")  # [g]
                    delta_sum += float((patched_ld - corr_ld).sum().item())

            effect = delta_sum / float(grouped.total_pairs)
            edges.append(
                {
                    "source": src.to_dict(),
                    "target": dst.to_dict(),
                    "source_label": src.label(),
                    "target_label": dst.label(),
                    "effect": effect,
                }
            )

    return sorted(edges, key=lambda e: abs(float(e["effect"])), reverse=True)


def _evaluate_tier_bar(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    circuit_comps: list[ComponentSpec],
    thresholds: dict[str, Any],
    seed: int,
    run_minimality_and_random: bool = True,
) -> dict[str, Any]:
    """Evaluate faithfulness, completeness, and optionally minimality & random baseline on one tier."""
    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )
    cached_groups = _precompute_tier_caches(loaded, grouped)
    all_comps = all_model_components(loaded)
    keep_set = set(circuit_comps)
    complement_set = set(all_comps) - keep_set

    # 1. Faithfulness (only circuit runs on clean)
    faithfulness, faith_per_prompt, clean_mean, corr_mean = _evaluate_keep_set(
        loaded, cached_groups, grouped.total_pairs, all_comps, keep_set
    )
    faith_pass = faithfulness >= float(thresholds["faithfulness_min"])

    # 2. Completeness (circuit ablated, rest runs on clean)
    completeness, _comp_per_prompt, _, _ = _evaluate_keep_set(
        loaded, cached_groups, grouped.total_pairs, all_comps, complement_set
    )
    comp_pass = completeness <= float(thresholds["completeness_max"])

    # Identify worst prompts for diagnostics
    prompt_diagnostics = []
    for i, pid in enumerate(grouped.pair_ids):
        prompt_diagnostics.append(
            {
                "pair_id": pid,
                "clean_prompt": pairs[i]["clean"],
                "circuit_only_ld": float(faith_per_prompt[i].item()),
            }
        )
    worst_prompts = sorted(prompt_diagnostics, key=lambda r: r["circuit_only_ld"])[:5]

    out: dict[str, Any] = {
        "n_pairs": grouped.total_pairs,
        "clean_mean": clean_mean,
        "corrupted_mean": corr_mean,
        "faithfulness": {
            "value": faithfulness,
            "threshold": float(thresholds["faithfulness_min"]),
            "passed": faith_pass,
        },
        "completeness": {
            "value": completeness,
            "threshold": float(thresholds["completeness_max"]),
            "passed": comp_pass,
        },
        "worst_prompts": worst_prompts,
    }

    if not run_minimality_and_random:
        return out

    # 3. Minimality (removing any single component lowers faithfulness by >= 0.02)
    min_drop_req = float(thresholds["minimality_min_drop"])
    per_comp_drops: list[dict[str, Any]] = []
    for c in circuit_comps:
        sub_keep = keep_set - {c}
        sub_faith, _, _, _ = _evaluate_keep_set(
            loaded, cached_groups, grouped.total_pairs, all_comps, sub_keep
        )
        drop = faithfulness - sub_faith
        per_comp_drops.append(
            {
                "component": c.label(),
                "faithfulness_without": sub_faith,
                "drop": drop,
                "passed": drop >= min_drop_req,
            }
        )
    min_drop_val = min((d["drop"] for d in per_comp_drops), default=0.0)
    min_pass = len(per_comp_drops) > 0 and all(d["passed"] for d in per_comp_drops)
    out["minimality"] = {
        "min_drop": min_drop_val,
        "threshold": min_drop_req,
        "passed": min_pass,
        "per_component": per_comp_drops,
    }

    # 4. Random baseline (100 random circuits of the same size, must exceed 95th percentile)
    n_samples = int(thresholds["random_baseline_n_samples"])
    pct = float(thresholds["random_baseline_percentile"])
    rng = random.Random(seed)
    k = min(len(circuit_comps), len(all_comps))
    rand_scores: list[float] = []
    for _ in range(n_samples):
        sample_keep = set(rng.sample(all_comps, k))
        r_faith, _, _, _ = _evaluate_keep_set(
            loaded, cached_groups, grouped.total_pairs, all_comps, sample_keep
        )
        rand_scores.append(r_faith)
    p95 = float(np.percentile(rand_scores, pct))
    rand_pass = faithfulness > p95
    out["random_baseline"] = {
        "n_samples": n_samples,
        "percentile": pct,
        "p95": p95,
        "mean": float(np.mean(rand_scores)),
        "circuit_faithfulness": faithfulness,
        "passed": rand_pass,
    }

    return out


@dataclass
class VerificationOutput:
    run_id: str
    passed: bool
    evidence_level: str
    report: dict[str, Any]
    run_json_path: Path | None


def verify_circuit(
    loaded: LoadedModel,
    behaviour_id: str,
    pairs_by_tier: dict[str, list[dict[str, Any]]],
    clean_target: str,
    corrupted_target: str,
    circuit_id: str,
    components: Sequence[ComponentSpec],
    data_hash: str,
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> VerificationOutput:
    """Run all five frozen verification bar tests on T1 and held-out T2, plus unscored T3."""
    if not components:
        raise ValueError("Circuit must contain at least one component.")

    created_at = utc_now_iso()
    thresholds = get_verification_thresholds()
    comp_list = list(components)

    t1_pairs = pairs_by_tier.get("T1", [])
    t2_pairs = pairs_by_tier.get("T2", [])
    t3_pairs = pairs_by_tier.get("T3", [])

    if not t1_pairs:
        raise ValueError("T1 pairs are required for verification.")
    if not t2_pairs:
        raise ValueError("Held-out T2 pairs are required for the verification bar.")

    t1_eval = _evaluate_tier_bar(
        loaded, t1_pairs, clean_target, corrupted_target, comp_list, thresholds, seed=seed, run_minimality_and_random=True
    )
    t2_eval = _evaluate_tier_bar(
        loaded, t2_pairs, clean_target, corrupted_target, comp_list, thresholds, seed=seed + 1000, run_minimality_and_random=True
    )
    t3_eval = (
        _evaluate_tier_bar(
            loaded, t3_pairs, clean_target, corrupted_target, comp_list, thresholds, seed=seed + 2000, run_minimality_and_random=False
        )
        if t3_pairs
        else None
    )

    t1_passed = (
        t1_eval["faithfulness"]["passed"]
        and t1_eval["completeness"]["passed"]
        and t1_eval["minimality"]["passed"]
        and t1_eval["random_baseline"]["passed"]
    )
    t2_passed = (
        t2_eval["faithfulness"]["passed"]
        and t2_eval["completeness"]["passed"]
        and t2_eval["minimality"]["passed"]
        and t2_eval["random_baseline"]["passed"]
    )
    all_passed = bool(t1_passed and t2_passed)

    failed_tests: list[str] = []
    for tier_lbl, ev in (("T1", t1_eval), ("T2", t2_eval)):
        for test_name in ("faithfulness", "completeness", "minimality", "random_baseline"):
            if not ev[test_name]["passed"]:
                failed_tests.append(f"{tier_lbl}.{test_name}")

    evidence_level = "verified" if all_passed else "tested"
    run_id = f"verify-{uuid.uuid4().hex[:10]}"

    report = {
        "run_id": run_id,
        "circuit_id": circuit_id,
        "model_id": loaded.spec.id,
        "passed": all_passed,
        "failed_tests": failed_tests,
        "evidence_level": evidence_level,
        "components": [c.to_dict() for c in comp_list],
        "faithfulness": t1_eval["faithfulness"],
        "completeness": t1_eval["completeness"],
        "minimality": t1_eval["minimality"],
        "random_baseline": t1_eval["random_baseline"],
        "held_out_t2": {
            "passed": t2_passed,
            "faithfulness": t2_eval["faithfulness"],
            "completeness": t2_eval["completeness"],
            "minimality": t2_eval["minimality"],
            "random_baseline": t2_eval["random_baseline"],
            "worst_prompts": t2_eval["worst_prompts"],
        },
        "t3_results": t3_eval,
        "t1_worst_prompts": t1_eval["worst_prompts"],
    }

    run_json_path: Path | None = None
    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = run_dir / "results.parquet"
        summary_rows = [
            {"tier": "T1", "test": "faithfulness", "value": t1_eval["faithfulness"]["value"], "passed": t1_eval["faithfulness"]["passed"]},
            {"tier": "T1", "test": "completeness", "value": t1_eval["completeness"]["value"], "passed": t1_eval["completeness"]["passed"]},
            {"tier": "T1", "test": "minimality", "value": t1_eval["minimality"]["min_drop"], "passed": t1_eval["minimality"]["passed"]},
            {"tier": "T1", "test": "random_baseline_p95", "value": t1_eval["random_baseline"]["p95"], "passed": t1_eval["random_baseline"]["passed"]},
            {"tier": "T2", "test": "faithfulness", "value": t2_eval["faithfulness"]["value"], "passed": t2_eval["faithfulness"]["passed"]},
            {"tier": "T2", "test": "completeness", "value": t2_eval["completeness"]["value"], "passed": t2_eval["completeness"]["passed"]},
            {"tier": "T2", "test": "minimality", "value": t2_eval["minimality"]["min_drop"], "passed": t2_eval["minimality"]["passed"]},
            {"tier": "T2", "test": "random_baseline_p95", "value": t2_eval["random_baseline"]["p95"], "passed": t2_eval["random_baseline"]["passed"]},
        ]
        pd.DataFrame(summary_rows).to_parquet(parquet_path, index=False)

        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": behaviour_id,
            "run_type": "verification",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": data_hash,
            "config": {
                "circuit_id": circuit_id,
                "components": [c.to_dict() for c in comp_list],
                "thresholds": thresholds,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": parquet_path.name,
            "evidence_level": evidence_level,
            "metrics": {
                "passed": all_passed,
                "failed_tests": failed_tests,
                "t1_faithfulness": t1_eval["faithfulness"]["value"],
                "t1_completeness": t1_eval["completeness"]["value"],
                "t2_faithfulness": t2_eval["faithfulness"]["value"],
                "t2_completeness": t2_eval["completeness"]["value"],
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return VerificationOutput(
        run_id=run_id,
        passed=all_passed,
        evidence_level=evidence_level,
        report=report,
        run_json_path=run_json_path,
    )


def render_circuit_report_markdown(
    behaviour: dict[str, Any],
    circuit: dict[str, Any],
    verification: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> str:
    """Render reproducible Markdown report with Mermaid circuit graph, verification table, T3, and manifest."""
    level = (verification or {}).get("evidence_level") or circuit.get("evidence_level", "observed")
    stamp = level.upper()

    lines = [
        f"# Circuit Report: {circuit['name']} [{stamp}]",
        "",
        "## Research Question",
        "Can the platform identify the internal circuit responsible for a particular model capability, and verify that circuit through causal interventions?",
        "",
        "## Behaviour",
        f"- **Name:** {behaviour['name']} (`{behaviour['id']}`)",
        f"- **Model:** `{behaviour['model_id']}`",
        f"- **Targets:** clean `{behaviour['clean_target']}` vs corrupted `{behaviour['corrupted_target']}`",
        f"- **Metric:** `{behaviour['metric']}`",
        f"- **Data Hash:** `{behaviour['data_hash']}`",
        "",
        "## Circuit Diagram",
        "```mermaid",
        "flowchart LR",
        "  embed[embed]",
        "  output[output]",
    ]
    comps = circuit.get("components", [])
    comp_labels = []
    for c in comps:
        lbl = f"L{c['layer']}.H{c['index']}" if c["kind"] == "head" else f"L{c['layer']}.MLP"
        comp_labels.append(lbl)
        safe = lbl.replace(".", "_")
        lines.append(f"  {safe}[{lbl}]")
        lines.append(f"  embed --> {safe}")
        lines.append(f"  {safe} --> output")

    for e in circuit.get("edges", []):
        s = e["source"]
        t = e["target"]
        sl = f"L{s['layer']}_H{s['index']}" if s["kind"] == "head" else f"L{s['layer']}_MLP"
        tl = f"L{t['layer']}_H{t['index']}" if t["kind"] == "head" else f"L{t['layer']}_MLP"
        eff = e.get("effect")
        lbl = f"|{eff:+.3f}|" if isinstance(eff, (int, float)) else ""
        lines.append(f"  {sl} -->{lbl} {tl}")
    lines.extend(["```", ""])

    lines.append("## Verification Bar")
    if not verification:
        lines.append("_No verification run has been executed for this circuit yet._")
    else:
        v = verification
        t2 = v["held_out_t2"]
        lines.extend(
            [
                f"- **Overall result:** {'PASS' if v['passed'] else 'FAIL'} (Evidence level: `{v['evidence_level']}`)",
                f"- **Run ID:** `{v['run_id']}`",
                "",
                "| Test | T1 Value | T2 (Held-out) Value | Threshold | Status |",
                "| --- | ---: | ---: | --- | --- |",
                f"| Faithfulness | {v['faithfulness']['value']:.3f} | {t2['faithfulness']['value']:.3f} | >= {v['faithfulness']['threshold']:.2f} | {'PASS' if (v['faithfulness']['passed'] and t2['faithfulness']['passed']) else 'FAIL'} |",
                f"| Completeness | {v['completeness']['value']:.3f} | {t2['completeness']['value']:.3f} | <= {v['completeness']['threshold']:.2f} | {'PASS' if (v['completeness']['passed'] and t2['completeness']['passed']) else 'FAIL'} |",
                f"| Minimality (min drop) | {v['minimality']['min_drop']:.3f} | {t2['minimality']['min_drop']:.3f} | >= {v['minimality']['threshold']:.2f} | {'PASS' if (v['minimality']['passed'] and t2['minimality']['passed']) else 'FAIL'} |",
                f"| Random baseline (95th, n={v['random_baseline']['n_samples']}) | {v['random_baseline']['p95']:.3f} | {t2['random_baseline']['p95']:.3f} | circuit > p95 | {'PASS' if (v['random_baseline']['passed'] and t2['random_baseline']['passed']) else 'FAIL'} |",
                "",
            ]
        )
        if v.get("failed_tests"):
            lines.append(f"**Failed tests:** {', '.join(v['failed_tests'])}")
            lines.append("")

        t3 = v.get("t3_results")
        lines.append("## T3 Results (Keyword-Free, Unscored)")
        if t3:
            lines.extend(
                [
                    f"- **T3 Faithfulness:** {t3['faithfulness']['value']:.3f} (no pass mark)",
                    f"- **T3 Completeness remaining:** {t3['completeness']['value']:.3f} (no pass mark)",
                    f"- **T3 Clean / Corrupted mean logit diff:** {t3['clean_mean']:+.3f} / {t3['corrupted_mean']:+.3f}",
                    "",
                ]
            )
        else:
            lines.append("_No T3 prompts provided._\n")

    lines.extend(
        [
            "## Limitations",
            "- T1/T2 prompts test keyword-driven punctuation (`def` vs `function` -> `):` vs `){`), which is narrower than general programming-language understanding.",
            "- Resample ablation uses corrupted contrast activations; zero-ablation and broader out-of-distribution prompts may differ.",
            "",
            "## Run Manifest",
            "```json",
            json.dumps(manifest or {}, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    return "\n".join(lines)
