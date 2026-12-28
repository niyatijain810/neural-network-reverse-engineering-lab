"""F10 & F11 tests: automatic circuit search, Colab status endpoint, and small SAE training."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from colab.train_small_sae import train_small_sae
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.contracts import validate_run_manifest
from core.models import load_bridge_model


def test_colab_status_and_f10_circuit_search_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_DB_PATH", str(tmp_path / "f10_lab.sqlite"))
    monkeypatch.setenv("LAB_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    with TestClient(app) as client:
        # 1. Colab status reports scripts and disconnected state locally
        status_resp = client.get("/colab/status")
        assert status_resp.status_code == 200
        st = status_resp.json()
        assert "sweep_circuits.py" in st["scripts"]
        assert "train_small_sae.py" in st["scripts"]

        # 2. Create behaviour from preset and run F10 circuit search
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

        sweep_resp = client.post(
            f"/behaviours/{beh['id']}/circuit-search?seed=42&prune_for_minimality=false"
        )
        assert sweep_resp.status_code == 200
        sweep = sweep_resp.json()
        assert sweep["total_model_components"] == 54
        assert len(sweep["curve"]) >= 16
        assert sweep["evidence_level"] == "tested"
        assert sweep["run_json_path"] is not None
        validate_run_manifest(json.loads(Path(sweep["run_json_path"]).read_text(encoding="utf-8")))


def test_f11_small_sae_training_reports_loss_recovered_and_dead_rate(tmp_path: Path) -> None:
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")
    beh = python_vs_js_punctuation_bpe_behaviour()
    prompts = [p["clean"] for p in beh.pairs_by_tier["T1"][:6]]

    res = train_small_sae(
        loaded=loaded,
        layer=0,
        prompts=prompts,
        d_sae=256,
        steps=10,
        output_dir=tmp_path,
        seed=42,
    )
    assert "loss_recovered" in res and isinstance(res["loss_recovered"], float)
    assert "dead_feature_rate" in res and 0.0 <= res["dead_feature_rate"] <= 1.0
    assert res["run_json_path"] is not None
    validate_run_manifest(json.loads(Path(res["run_json_path"]).read_text(encoding="utf-8")))
