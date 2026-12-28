"""F8 manifest replay reproducibility tests and live run cancellation test."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from core.attribution import run_attribution_patching, run_gate_0
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.models import load_bridge_model
from core.replay import replay_from_manifest


def test_f8_replay_from_manifest_matches_within_tolerance(tmp_path: Path) -> None:
    beh = python_vs_js_punctuation_bpe_behaviour()
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")
    t1 = beh.pairs_by_tier["T1"]

    gate = run_gate_0(
        loaded=loaded,
        pairs=t1,
        clean_target=beh.clean_target,
        corrupted_target=beh.corrupted_target,
        behaviour_id=beh.id,
        tier="T1",
        artifacts_dir=tmp_path,
        seed=42,
    )
    assert gate.run_json_path is not None
    gate_replay = replay_from_manifest(
        gate.run_json_path, beh.pairs_by_tier, beh.clean_target, beh.corrupted_target, tol=1e-4
    )
    assert gate_replay["matched"] is True
    assert gate_replay["max_diff"] < 1e-4

    atp = run_attribution_patching(
        loaded=loaded,
        pairs=t1,
        clean_target=beh.clean_target,
        corrupted_target=beh.corrupted_target,
        behaviour_id=beh.id,
        tier="T1",
        artifacts_dir=tmp_path,
        seed=42,
    )
    assert atp.run_json_path is not None
    atp_replay = replay_from_manifest(
        atp.run_json_path, beh.pairs_by_tier, beh.clean_target, beh.corrupted_target, tol=1e-4
    )
    assert atp_replay["matched"] is True
    assert atp_replay["max_diff"] < 1e-4


def test_cancel_running_job_endpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_DB_PATH", str(tmp_path / "cancel_lab.sqlite"))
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

        started = client.post(
            "/runs",
            json={
                "behaviour_id": beh["id"],
                "run_type": "patching",
                "seed": 42,
                "config": {"method": "patch", "tier": "T1"},
            },
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]

        cancel_resp = client.post(f"/runs/{run_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] in ("cancelled", "completed")

        # Give background thread a brief moment to observe cancellation flag and exit cleanly
        time.sleep(0.5)
        final_run = client.get(f"/runs/{run_id}").json()
        assert final_run["status"] in ("cancelled", "completed")
