"""M5 tests: pretrained SAE browser, reconstruction quality, feature details, and live steering."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from core.contracts import validate_run_manifest


def test_m5_sae_browser_and_steering_on_pythia_70m(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_DB_PATH", str(tmp_path / "m5_lab.sqlite"))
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
        bid = beh["id"]

        # 1. List available pretrained SAE layers
        layers_resp = client.get(f"/behaviours/{bid}/sae/layers")
        assert layers_resp.status_code == 200
        layers = layers_resp.json()
        assert len(layers) == 6
        assert layers[0]["hook_name"] == "blocks.0.hook_resid_post"

        # 2. Inspect layer 0 SAE (reconstruction quality + top differential features)
        l0_resp = client.get(f"/behaviours/{bid}/sae/0?tier=T1&top_k=10")
        assert l0_resp.status_code == 200
        l0 = l0_resp.json()
        assert l0["evidence_level"] == "observed"
        rq = l0["reconstruction_quality"]
        assert rq["cosine_similarity"] > 0.8
        assert rq["d_sae"] == 32768
        assert len(l0["features"]) == 10

        run_json = tmp_path / "artifacts" / l0["run_id"] / "run.json"
        assert run_json.exists()
        validate_run_manifest(json.loads(run_json.read_text(encoding="utf-8")))

        # 3. Feature detail (top activating snippets + promoted tokens)
        top_idx = l0["features"][0]["index"]
        detail_resp = client.get(f"/features/0/{top_idx}?behaviour_id={bid}&tier=T1")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["evidence_level"] == "observed"
        assert len(detail["top_snippets"]) > 0
        assert len(detail["promoted_tokens"]) == 10

        print(f"\n=== M5 SAE Browser (pythia-70m-deduped, blocks.0.hook_resid_post) ===")
        print(
            f"  Reconstruction quality: status={rq['quality_status']} | "
            f"explained_var={rq['explained_variance']:.4f} | cos_sim={rq['cosine_similarity']:.4f} | "
            f"MSE={rq['mse']:.4f} | L0={rq['l0_sparsity']:.1f}"
        )
        print(
            f"  Top differential feature: L0.F{top_idx} (diff={l0['features'][0]['diff']:+.3f}) | "
            f"top promoted tokens: {[t['token'] for t in detail['promoted_tokens'][:5]]}"
        )

        # 4. Live steering (suppress feature: scale=0.0 -> Tested)
        steer_resp = client.post(f"/features/0/{top_idx}/steer?behaviour_id={bid}&scale=0.0&tier=T1")
        assert steer_resp.status_code == 200
        steer = steer_resp.json()
        assert steer["evidence_level"] == "tested"
        assert len(steer["per_prompt"]) == 20
        print(
            f"  Suppress L0.F{top_idx} (0x): clean={steer['clean_metric']:+.3f} -> "
            f"steered={steer['steered_metric']:+.3f} (delta={steer['delta_logit_diff']:+.4f})"
        )
