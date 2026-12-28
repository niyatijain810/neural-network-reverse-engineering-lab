"""F11: Train a small ReLU Sparse Autoencoder on TransformerBridge residual activations.

Reports CE loss recovered and dead feature rate, and saves safetensors weights + run.json.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.contracts import (
    collect_versions,
    compute_data_hash,
    utc_now_iso,
    write_run_manifest,
)
from core.models import LoadedModel, load_bridge_model


class SmallReLUSAE(nn.Module):
    """Minimal ReLU Sparse Autoencoder with unit-norm decoder columns."""

    def __init__(self, d_in: int, d_sae: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.W_enc = nn.Parameter(torch.randn(d_in, d_sae) * (1.0 / (d_in**0.5)))  # [d_in, d_sae]
        self.b_enc = nn.Parameter(torch.zeros(d_sae))  # [d_sae]
        self.W_dec = nn.Parameter(torch.randn(d_sae, d_in) * (1.0 / (d_sae**0.5)))  # [d_sae, d_in]
        self.b_dec = nn.Parameter(torch.zeros(d_in))  # [d_in]
        self._normalize_decoder()

    @torch.no_grad()
    def _normalize_decoder(self) -> None:
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # [d_sae, 1]
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [..., d_in] -> returns [..., d_sae]
        return F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        # f shape: [..., d_sae] -> returns [..., d_in]
        return f @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f


def _mean_ce_loss(logits: torch.Tensor, tokens: torch.Tensor) -> float:
    """Next-token cross-entropy loss.

    Shapes:
        logits: [batch, seq, vocab]
        tokens: [batch, seq]
    """
    assert logits.ndim == 3 and tokens.ndim == 2
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])  # [B*(S-1), vocab]
    shift_labels = tokens[:, 1:].reshape(-1)  # [B*(S-1)]
    return float(F.cross_entropy(shift_logits, shift_labels).item())


def train_small_sae(
    loaded: LoadedModel,
    layer: int,
    prompts: list[str],
    d_sae: int = 1024,
    steps: int = 100,
    lr: float = 1e-3,
    l1_coeff: float = 1e-3,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a small ReLU SAE on cached residual activations and evaluate loss recovered + dead feature rate."""
    created_at = utc_now_iso()
    torch.manual_seed(seed)
    hook_name = f"blocks.{layer}.hook_resid_post"

    # 1. Extract residual activations on prompts
    acts_list: list[torch.Tensor] = []
    tokenized_prompts: list[torch.Tensor] = []
    with torch.no_grad():
        for text in prompts:
            toks = loaded.tokenizer(text, return_tensors="pt")["input_ids"].to(loaded.device)  # [1, seq]
            if toks.shape[1] < 2:
                continue
            tokenized_prompts.append(toks)
            _, cache = loaded.model.run_with_cache(toks, names_filter=lambda n: n == hook_name)
            acts_list.append(cache[hook_name][0].detach())  # [seq, d_model]

    x_all = torch.cat(acts_list, dim=0)  # [N_tokens, d_model]
    d_in = int(x_all.shape[-1])

    sae = SmallReLUSAE(d_in=d_in, d_sae=d_sae).to(loaded.device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    final_mse = 0.0
    for _ in range(steps):
        opt.zero_grad()
        x_hat, feats = sae(x_all)  # x_hat: [N, d_in], feats: [N, d_sae]
        mse_loss = (x_all - x_hat).pow(2).mean()
        l1_loss = feats.abs().mean()
        loss = mse_loss + l1_coeff * l1_loss
        loss.backward()
        opt.step()
        sae._normalize_decoder()
        final_mse = float(mse_loss.item())

    # 2. Evaluate dead feature rate, L0, and CE loss recovered
    sae.eval()
    with torch.no_grad():
        x_hat, feats = sae(x_all)  # feats: [N, d_sae]
        ever_active = (feats > 0).any(dim=0)  # [d_sae]
        dead_feature_rate = float((~ever_active).float().mean().item())
        l0_sparsity = float((feats > 0).float().sum(dim=-1).mean().item())
        var = float((x_all - x_all.mean(dim=0, keepdim=True)).pow(2).mean().item())
        explained_variance = 1.0 - final_mse / max(var, 1e-8)

        # CE loss recovered: (loss_zero_ablate - loss_sae_recon) / (loss_zero_ablate - loss_clean)
        clean_ce_sum = 0.0
        recon_ce_sum = 0.0
        zero_ce_sum = 0.0
        for toks in tokenized_prompts:
            clean_logits = loaded.forward_logits(toks)  # [1, seq, vocab]
            clean_ce_sum += _mean_ce_loss(clean_logits, toks)

            recon_logits = loaded.model.run_with_hooks(
                toks,
                fwd_hooks=[(hook_name, lambda act, hook: sae(act)[0])],
            )  # [1, seq, vocab]
            recon_ce_sum += _mean_ce_loss(recon_logits, toks)

            zero_logits = loaded.model.run_with_hooks(
                toks,
                fwd_hooks=[(hook_name, lambda act, hook: torch.zeros_like(act))],
            )  # [1, seq, vocab]
            zero_ce_sum += _mean_ce_loss(zero_logits, toks)

        n_p = float(len(tokenized_prompts))
        clean_ce = clean_ce_sum / n_p
        recon_ce = recon_ce_sum / n_p
        zero_ce = zero_ce_sum / n_p
        denom = max(zero_ce - clean_ce, 1e-8)
        loss_recovered = (zero_ce - recon_ce) / denom

    run_id = f"sae-train-l{layer}-{uuid.uuid4().hex[:8]}"
    run_json_path: Path | None = None
    weights_path: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        weights_path = run_dir / "tensors.safetensors"
        save_file({k: v.detach().to("cpu").contiguous().clone() for k, v in sae.state_dict().items()}, str(weights_path))
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": None,
            "run_type": "sae_inspect",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": compute_data_hash(prompts),
            "config": {
                "layer": layer,
                "hook_name": hook_name,
                "d_in": d_in,
                "d_sae": d_sae,
                "steps": steps,
                "lr": lr,
                "l1_coeff": l1_coeff,
            },
            "artifact_path": str(run_dir),
            "tensors_file": weights_path.name,
            "results_file": None,
            "evidence_level": "observed",
            "metrics": {
                "loss_recovered": loss_recovered,
                "dead_feature_rate": dead_feature_rate,
                "explained_variance": explained_variance,
                "l0_sparsity": l0_sparsity,
                "final_mse": final_mse,
                "clean_ce": clean_ce,
                "recon_ce": recon_ce,
                "zero_ce": zero_ce,
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return {
        "run_id": run_id,
        "layer": layer,
        "d_sae": d_sae,
        "steps": steps,
        "loss_recovered": loss_recovered,
        "dead_feature_rate": dead_feature_rate,
        "explained_variance": explained_variance,
        "l0_sparsity": l0_sparsity,
        "final_mse": final_mse,
        "run_json_path": str(run_json_path) if run_json_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small SAE on TransformerBridge residual activations.")
    parser.add_argument("--model", default="pythia-70m-deduped")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--d-sae", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/colab_sae"))
    args = parser.parse_args()

    beh = python_vs_js_punctuation_bpe_behaviour()
    prompts = [p["clean"] for p in beh.pairs_by_tier["T1"]] + [p["corrupted"] for p in beh.pairs_by_tier["T1"]]
    loaded = load_bridge_model(args.model, device=args.device)
    res = train_small_sae(
        loaded=loaded,
        layer=args.layer,
        prompts=prompts,
        d_sae=args.d_sae,
        steps=args.steps,
        output_dir=args.output_dir,
    )
    print(
        f"SAE trained ({res['run_id']}): loss_recovered={res['loss_recovered']:.3f} | "
        f"dead_feature_rate={res['dead_feature_rate']:.1%} | "
        f"explained_var={res['explained_variance']:.3f} | L0={res['l0_sparsity']:.1f}"
    )


if __name__ == "__main__":
    main()
