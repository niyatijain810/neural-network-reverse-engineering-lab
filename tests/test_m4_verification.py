"""M4 tests: path patching topology enforcement, 5-test verification bar, and Markdown report export."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.contracts import validate_run_manifest
from core.models import load_bridge_model
from core.patching import ComponentSpec
from core.verification import trace_circuit_edges, verify_circuit


def test_m4_path_patching_respects_pythia_parallel_topology() -> None:
    """Pythia runs attention and MLP in parallel: same-layer head -> mlp edges must never appear."""
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")
    behaviour = python_vs_js_punctuation_bpe_behaviour()
    comps = [
        ComponentSpec(layer=0, kind="head", index=0),
        ComponentSpec(layer=0, kind="mlp"),
        ComponentSpec(layer=2, kind="head", index=0),
    ]
    edges = trace_circuit_edges(
        loaded=loaded,
        pairs=behaviour.pairs_by_tier["T1"][:4],
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        components=comps,
    )
    assert len(edges) > 0
    for e in edges:
        s = e["source"]
        t = e["target"]
        assert t["layer"] > s["layer"], f"Invalid same/backward layer edge on parallel Pythia: {e}"


def test_m4_verification_bar_and_markdown_report_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Run all five frozen verification bar tests (n=100 random circuits, T1 + T2 + T3) via API and export report."""
    monkeypatch.setenv("LAB_DB_PATH", str(tmp_path / "m4_lab.sqlite"))
    monkeypatch.setenv("LAB_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    with TestClient(app) as client:
        preset = client.get("/behaviours/presets").json()[0]
        beh = client.post(
            "/behaviours",
            json={
                "name": preset["name"],
                "model_id": preset["model_id"],
                "clean_target": preset["clean_target"],
                "corrupted_target": preset["corrupted_target"],
                "metric": "logit_diff",
                "pairs_by_tier": preset["pairs_by_tier"],
            },
        ).json()

        # Candidate circuit from M2 top causal components on Pythia-70M
        candidate_components = [
            {"layer": 0, "kind": "mlp", "index": None},
            {"layer": 0, "kind": "head", "index": 0},
            {"layer": 0, "kind": "head", "index": 4},
            {"layer": 2, "kind": "head", "index": 0},
        ]
        cir = client.post(
            "/circuits",
            json={
                "behaviour_id": beh["id"],
                "name": "Pythia-70M Python vs JS candidate",
                "components": candidate_components,
                "edges": [],
            },
        ).json()
        cid = cir["id"]

        # Trace edges via path patching
        traced = client.post(f"/circuits/{cid}/trace?tier=T1")
        assert traced.status_code == 200
        traced_json = traced.json()
        assert len(traced_json["edges"]) > 0

        # Run full 5-test verification bar
        ver_resp = client.post(f"/circuits/{cid}/verify?seed=42")
        assert ver_resp.status_code == 200
        v = ver_resp.json()

        print("\n=== M4 Verification Bar Report (Pythia-70M candidate circuit) ===")
        print(f"  Overall PASS: {v['passed']} | evidence_level={v['evidence_level']}")
        print(f"  T1 Faithfulness:  {v['faithfulness']['value']:.3f} (bar >= {v['faithfulness']['threshold']})")
        print(f"  T1 Completeness:  {v['completeness']['value']:.3f} (bar <= {v['completeness']['threshold']})")
        print(f"  T1 Minimality:    {v['minimality']['min_drop']:.3f} (bar >= {v['minimality']['threshold']})")
        print(f"  T1 Random p95:    {v['random_baseline']['p95']:.3f} (n={v['random_baseline']['n_samples']})")
        t2 = v["held_out_t2"]
        print(f"  T2 Faithfulness:  {t2['faithfulness']['value']:.3f} | T2 Completeness: {t2['completeness']['value']:.3f}")
        print(f"  T2 Minimality:    {t2['minimality']['min_drop']:.3f} | T2 Random p95: {t2['random_baseline']['p95']:.3f}")
        print(f"  T3 (unscored):    faithfulness={v['t3_results']['faithfulness']['value']:.3f}, completeness={v['t3_results']['completeness']['value']:.3f}")
        if v["failed_tests"]:
            print(f"  Failed tests:     {v['failed_tests']}")

        assert v["random_baseline"]["n_samples"] == 100
        assert v["evidence_level"] in ("tested", "verified")
        assert v["t3_results"] is not None

        # Verify run.json manifest written and conforms to contracts/run.schema.json
        run_rec = client.get(f"/runs/{v['run_id']}").json()
        manifest_path = Path(run_rec["artifact_path"]) / "run.json"
        assert manifest_path.exists()
        validate_run_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))

        # Export Markdown report with embedded manifest
        rep_resp = client.get(f"/circuits/{cid}/report")
        assert rep_resp.status_code == 200
        md = rep_resp.text
        assert "## Verification Bar" in md
        assert "## T3 Results" in md
        assert "## Run Manifest" in md
        assert v["run_id"] in md
