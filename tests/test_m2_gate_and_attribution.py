"""M2 tests: Python vs JS T1/T2/T3 dataset validation, Gate 0, DLA, AtP, and patching confirmation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from core.attribution import (
    confirm_components_by_patching,
    run_attribution_patching,
    run_direct_logit_attribution,
    run_gate_0,
)
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.contracts import validate_run_manifest
from core.models import load_bridge_model, validate_prompt_pair_lengths
from core.patching import ComponentSpec


def test_python_vs_js_bpe_tiers_have_equal_token_lengths() -> None:
    behaviour = python_vs_js_punctuation_bpe_behaviour()
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")
    for tier, pairs in behaviour.pairs_by_tier.items():
        assert len(pairs) >= 12, f"Expected >= 12 pairs in {tier}"
        validate_prompt_pair_lengths(loaded.tokenizer, pairs)

    # T3 must contain no `def` or `function` keywords
    for pair in behaviour.pairs_by_tier["T3"]:
        assert "def " not in pair["clean"]
        assert "function " not in pair["corrupted"]


def test_m2_gate_0_and_attribution_pipeline_on_pythia_70m(tmp_path: Path) -> None:
    behaviour = python_vs_js_punctuation_bpe_behaviour()
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")
    t1_pairs = behaviour.pairs_by_tier["T1"]

    # 1. Gate 0
    gate = run_gate_0(
        loaded=loaded,
        pairs=t1_pairs,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        behaviour_id=behaviour.id,
        tier="T1",
        artifacts_dir=tmp_path,
        seed=42,
    )
    assert gate.summary.passed is True
    assert gate.summary.correct_sign_fraction >= 0.90
    assert len(gate.summary.per_prompt) == len(t1_pairs)
    assert gate.run_json_path is not None and gate.run_json_path.exists()
    assert gate.results_parquet_path is not None and gate.results_parquet_path.exists()
    validate_run_manifest(json.loads(gate.run_json_path.read_text(encoding="utf-8")))
    gate_df = pd.read_parquet(gate.results_parquet_path)
    assert len(gate_df) == len(t1_pairs)

    # 2. Direct Logit Attribution (Observed)
    dla = run_direct_logit_attribution(
        loaded=loaded,
        pairs=t1_pairs,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        behaviour_id=behaviour.id,
        tier="T1",
        artifacts_dir=tmp_path,
        seed=42,
    )
    assert dla.head_scores.shape == (6, 8)
    assert dla.mlp_scores.shape == (6,)
    assert dla.run_json_path is not None
    dla_manifest = json.loads(dla.run_json_path.read_text(encoding="utf-8"))
    validate_run_manifest(dla_manifest)
    assert dla_manifest["evidence_level"] == "observed"

    # 3. Attribution Patching (Observed)
    atp = run_attribution_patching(
        loaded=loaded,
        pairs=t1_pairs,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        behaviour_id=behaviour.id,
        tier="T1",
        artifacts_dir=tmp_path,
        seed=42,
    )
    assert atp.head_scores.shape == (6, 8)
    assert atp.mlp_scores.shape == (6,)
    assert atp.run_json_path is not None
    atp_manifest = json.loads(atp.run_json_path.read_text(encoding="utf-8"))
    validate_run_manifest(atp_manifest)
    assert atp_manifest["evidence_level"] == "observed"

    # 4. Real activation patching confirmation (Tested) on top nominee
    top_comp = atp.ranked_components[0].component
    assert isinstance(top_comp, ComponentSpec)
    confirmed = confirm_components_by_patching(
        loaded=loaded,
        pairs=t1_pairs,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        components=[top_comp],
        seed=42,
    )
    assert len(confirmed) == 1
    assert confirmed[0]["evidence_level"] == "tested"
    assert abs(float(confirmed[0]["recovery"])) > 0.2
