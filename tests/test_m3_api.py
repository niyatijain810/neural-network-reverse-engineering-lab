"""M3 API integration tests against real Pythia-70M runs (no mocks)."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app


def test_m3_api_end_to_end_real_pythia_70m(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_DB_PATH", str(tmp_path / "test_lab.sqlite"))
    monkeypatch.setenv("LAB_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    with TestClient(app) as client:
        # 1. GET /models
        r = client.get("/models")
        assert r.status_code == 200
        model_ids = [m["id"] for m in r.json()]
        assert model_ids == ["gpt2", "pythia-70m-deduped", "pythia-160m-deduped"]

        # 2. POST /behaviours rejects unequal token length with offending pair
        bad_resp = client.post(
            "/behaviours",
            json={
                "name": "Bad lengths",
                "model_id": "pythia-70m-deduped",
                "clean_target": "):",
                "corrupted_target": "){",
                "metric": "logit_diff",
                "pairs_by_tier": {
                    "T1": [
                        {
                            "id": "bad-pair",
                            "clean": "def add(a, b",
                            "corrupted": "function compute_total_value(alpha, beta, gamma",
                        }
                    ]
                },
            },
        )
        assert bad_resp.status_code == 422
        assert "bad-pair" in str(bad_resp.json())

        # 3. Load canonical preset and create behaviour
        presets = client.get("/behaviours/presets").json()
        preset = presets[0]
        create_resp = client.post(
            "/behaviours",
            json={
                "name": preset["name"],
                "model_id": preset["model_id"],
                "clean_target": preset["clean_target"],
                "corrupted_target": preset["corrupted_target"],
                "metric": "logit_diff",
                "pairs_by_tier": preset["pairs_by_tier"],
            },
        )
        assert create_resp.status_code == 201
        behaviour = create_resp.json()
        bid = behaviour["id"]

        # 4. Run Gate 0
        gate_resp = client.post(f"/behaviours/{bid}/gate?tier=T1")
        assert gate_resp.status_code == 200
        gate = gate_resp.json()
        assert gate["passed"] is True
        assert gate["correct_sign_fraction"] >= 0.90
        assert gate["evidence_level"] == "observed"
        assert len(gate["per_prompt"]) == 20

        # 5. Start Attribution Patching run and wait for completion
        run_resp = client.post(
            "/runs",
            json={
                "behaviour_id": bid,
                "run_type": "attribution",
                "seed": 42,
                "config": {"method": "atp", "tier": "T1"},
            },
        )
        assert run_resp.status_code == 202
        run_id = run_resp.json()["run_id"]

        run_data = None
        for _ in range(60):
            poll = client.get(f"/runs/{run_id}").json()
            if poll["status"] in ("completed", "failed"):
                run_data = poll
                break
            time.sleep(0.25)
        assert run_data is not None and run_data["status"] == "completed"
        assert run_data["evidence_level"] == "observed"
        assert len(run_data["metrics"]["head_scores"]) == 6
        assert len(run_data["metrics"]["head_scores"][0]) == 8
        assert len(run_data["metrics"]["mlp_scores"]) == 6

        # 6. Fetch real head attention pattern
        attn_resp = client.get(f"/behaviours/{bid}/attention/0/4")
        assert attn_resp.status_code == 200
        attn = attn_resp.json()
        assert len(attn["tokens"]) > 0
        assert len(attn["pattern"]) == len(attn["tokens"])

        # 7. Run live intervention on L0.MLP with random baseline
        int_resp = client.post(
            "/interventions",
            json={
                "behaviour_id": bid,
                "components": [{"layer": 0, "kind": "mlp", "index": None}],
                "method": "patch",
                "positions": "all",
                "tier": "T1",
                "seed": 42,
                "n_random_baseline": 4,
            },
        )
        assert int_resp.status_code == 200
        iv = int_resp.json()
        assert iv["evidence_level"] == "tested"
        assert iv["recovery"] > 0.3
        assert iv["random_baseline_p95"] is not None
        assert len(iv["per_prompt"]) == 20
