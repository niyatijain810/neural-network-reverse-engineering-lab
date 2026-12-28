"""Model loading via TransformerBridge and prompt-pair tokenization/validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformer_lens.model_bridge import TransformerBridge

from core.contracts import ModelSpec, compute_data_hash, get_model_spec


class TokenLengthMismatchError(ValueError):
    """Raised when a clean/corrupted prompt pair does not have equal token length."""

    def __init__(
        self,
        pair_id: str,
        clean_text: str,
        corrupted_text: str,
        clean_len: int,
        corrupted_len: int,
    ) -> None:
        self.pair_id = pair_id
        self.clean_text = clean_text
        self.corrupted_text = corrupted_text
        self.clean_len = clean_len
        self.corrupted_len = corrupted_len
        super().__init__(
            f"Token length mismatch for pair '{pair_id}': "
            f"clean ({clean_len} tokens)={clean_text!r} vs "
            f"corrupted ({corrupted_len} tokens)={corrupted_text!r}"
        )


@dataclass
class LoadedModel:
    """Wrapper around a TransformerBridge model and its frozen ModelSpec."""

    spec: ModelSpec
    model: TransformerBridge
    tokenizer: Any
    model_revision: str
    device: str

    @property
    def n_layers(self) -> int:
        return int(self.model.cfg.n_layers)

    @property
    def n_heads(self) -> int:
        return int(self.model.cfg.n_heads)

    @property
    def d_model(self) -> int:
        return int(self.model.cfg.d_model)

    @property
    def d_head(self) -> int:
        return int(self.model.cfg.d_head)

    @property
    def d_mlp(self) -> int:
        return int(self.model.cfg.d_mlp)

    def forward_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return logits [batch, seq, vocab]."""
        assert tokens.ndim == 2, f"Expected tokens [batch, seq], got {tuple(tokens.shape)}"
        tokens_dev = tokens.to(self.device)  # shape: [batch, seq]
        with torch.no_grad():
            logits = self.model(tokens_dev)  # shape: [batch, seq, vocab]
        assert logits.ndim == 3, f"Expected logits [batch, seq, vocab], got {tuple(logits.shape)}"
        return logits


_MODEL_CACHE: dict[tuple[str, str], LoadedModel] = {}


def load_bridge_model(
    model_id: str,
    device: str = "cpu",
    use_cache: bool = True,
) -> LoadedModel:
    """Load an allow-listed model via TransformerBridge.boot_transformers."""
    spec = get_model_spec(model_id)
    cache_key = (spec.id, device)
    if use_cache and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    bridge = TransformerBridge.boot_transformers(spec.bridge_name, device=device)
    bridge.eval()

    # Verify loaded model geometry matches frozen contract
    assert int(bridge.cfg.n_layers) == spec.n_layers, (
        f"Layer count mismatch for {spec.id}: {bridge.cfg.n_layers} != {spec.n_layers}"
    )
    assert int(bridge.cfg.n_heads) == spec.n_heads, (
        f"Head count mismatch for {spec.id}: {bridge.cfg.n_heads} != {spec.n_heads}"
    )
    assert int(bridge.cfg.d_model) == spec.d_model, (
        f"d_model mismatch for {spec.id}: {bridge.cfg.d_model} != {spec.d_model}"
    )

    revision = getattr(bridge.original_model.config, "_commit_hash", None) or "main"
    loaded = LoadedModel(
        spec=spec,
        model=bridge,
        tokenizer=bridge.tokenizer,
        model_revision=str(revision),
        device=device,
    )
    if use_cache:
        _MODEL_CACHE[cache_key] = loaded
    return loaded


def validate_prompt_pair_lengths(
    tokenizer: Any,
    pairs: list[dict[str, Any]],
) -> list[tuple[list[int], list[int]]]:
    """Ensure every clean/corrupted prompt pair has identical token length.

    Returns list of (clean_ids, corrupted_ids) lists if all pairs pass.
    Raises TokenLengthMismatchError on the first offending pair.
    """
    if not pairs:
        raise ValueError("Prompt pairs list must not be empty.")

    tokenized: list[tuple[list[int], list[int]]] = []
    for idx, pair in enumerate(pairs):
        pair_id = str(pair.get("id", f"pair-{idx}"))
        clean_text = str(pair["clean"])
        corrupted_text = str(pair["corrupted"])
        clean_ids: list[int] = tokenizer.encode(clean_text, add_special_tokens=False)
        corrupted_ids: list[int] = tokenizer.encode(corrupted_text, add_special_tokens=False)
        if len(clean_ids) != len(corrupted_ids):
            raise TokenLengthMismatchError(
                pair_id=pair_id,
                clean_text=clean_text,
                corrupted_text=corrupted_text,
                clean_len=len(clean_ids),
                corrupted_len=len(corrupted_ids),
            )
        tokenized.append((clean_ids, corrupted_ids))
    return tokenized


def _single_token_id(tokenizer: Any, text: str) -> int:
    ids: list[int] = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"Target token {text!r} must encode to exactly 1 token, got {len(ids)} tokens: {ids}"
        )
    return int(ids[0])


@dataclass(frozen=True)
class TokenizedBatch:
    """Validated batch of clean/corrupted prompt pairs and single-token targets."""

    pair_ids: list[str]
    clean_tokens: torch.Tensor  # shape: [batch, seq]
    corrupted_tokens: torch.Tensor  # shape: [batch, seq]
    clean_target_ids: torch.Tensor  # shape: [batch]
    corrupted_target_ids: torch.Tensor  # shape: [batch]
    data_hash: str
    raw_pairs: list[dict[str, Any]]


def tokenize_pairs(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    default_clean_target: str | None = None,
    default_corrupted_target: str | None = None,
) -> TokenizedBatch:
    """Validate and tokenize clean/corrupted prompt pairs into rectangular tensors.

    Shapes:
        clean_tokens: [batch, seq]
        corrupted_tokens: [batch, seq]
        clean_target_ids: [batch]
        corrupted_target_ids: [batch]
    """
    tok = loaded.tokenizer
    tokenized = validate_prompt_pair_lengths(tok, pairs)

    lengths = {len(c) for c, _ in tokenized}
    if len(lengths) != 1:
        raise ValueError(
            f"All pairs in a single tensor batch must share sequence length; got lengths {sorted(lengths)}"
        )

    pair_ids: list[str] = []
    clean_rows: list[list[int]] = []
    corrupted_rows: list[list[int]] = []
    clean_targets: list[int] = []
    corrupted_targets: list[int] = []

    for idx, (pair, (c_ids, x_ids)) in enumerate(zip(pairs, tokenized)):
        pair_ids.append(str(pair.get("id", f"pair-{idx}")))
        clean_rows.append(c_ids)
        corrupted_rows.append(x_ids)
        c_tok = pair.get("clean_target", default_clean_target)
        x_tok = pair.get("corrupted_target", default_corrupted_target)
        if c_tok is None or x_tok is None:
            raise ValueError(f"Missing clean_target or corrupted_target for pair '{pair_ids[-1]}'")
        clean_targets.append(_single_token_id(tok, str(c_tok)))
        corrupted_targets.append(_single_token_id(tok, str(x_tok)))

    clean_tensor = torch.tensor(clean_rows, dtype=torch.long)  # shape: [batch, seq]
    corrupted_tensor = torch.tensor(corrupted_rows, dtype=torch.long)  # shape: [batch, seq]
    clean_target_tensor = torch.tensor(clean_targets, dtype=torch.long)  # shape: [batch]
    corrupted_target_tensor = torch.tensor(corrupted_targets, dtype=torch.long)  # shape: [batch]

    assert clean_tensor.shape == corrupted_tensor.shape
    assert clean_target_tensor.shape == (len(pairs),)
    assert corrupted_target_tensor.shape == (len(pairs),)

    return TokenizedBatch(
        pair_ids=pair_ids,
        clean_tokens=clean_tensor,
        corrupted_tokens=corrupted_tensor,
        clean_target_ids=clean_target_tensor,
        corrupted_target_ids=corrupted_target_tensor,
        data_hash=compute_data_hash(pairs),
        raw_pairs=pairs,
    )


@dataclass(frozen=True)
class GroupedTokenizedBatch:
    """Pairs grouped by exact sequence length so mixed-length datasets run with zero padding."""

    groups: list[tuple[list[int], TokenizedBatch]]
    total_pairs: int
    pair_ids: list[str]
    data_hash: str
    raw_pairs: list[dict[str, Any]]


def tokenize_pairs_grouped(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    default_clean_target: str | None = None,
    default_corrupted_target: str | None = None,
) -> GroupedTokenizedBatch:
    """Validate equal clean/corrupted lengths per pair and bucket pairs by sequence length."""
    tokenized = validate_prompt_pair_lengths(loaded.tokenizer, pairs)
    buckets: dict[int, list[int]] = {}
    for idx, (c_ids, _) in enumerate(tokenized):
        buckets.setdefault(len(c_ids), []).append(idx)

    groups: list[tuple[list[int], TokenizedBatch]] = []
    for seq_len in sorted(buckets.keys()):
        indices = buckets[seq_len]
        sub_pairs = [pairs[i] for i in indices]
        sub_batch = tokenize_pairs(
            loaded,
            sub_pairs,
            default_clean_target=default_clean_target,
            default_corrupted_target=default_corrupted_target,
        )
        groups.append((indices, sub_batch))

    pair_ids = [str(p.get("id", f"pair-{i}")) for i, p in enumerate(pairs)]
    return GroupedTokenizedBatch(
        groups=groups,
        total_pairs=len(pairs),
        pair_ids=pair_ids,
        data_hash=compute_data_hash(pairs),
        raw_pairs=pairs,
    )
