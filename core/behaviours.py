"""Canonical behaviour definitions and tiered contrast prompt datasets (T1, T2, T3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.contracts import compute_data_hash


@dataclass(frozen=True)
class BehaviourSpec:
    id: str
    name: str
    clean_target: str
    corrupted_target: str
    metric: str
    pairs_by_tier: dict[str, list[dict[str, Any]]]

    @property
    def data_hash(self) -> str:
        return compute_data_hash(
            {
                "id": self.id,
                "clean_target": self.clean_target,
                "corrupted_target": self.corrupted_target,
                "metric": self.metric,
                "pairs_by_tier": self.pairs_by_tier,
            }
        )


def python_vs_js_punctuation_behaviour() -> BehaviourSpec:
    """First behaviour from Section 2 of the build document.

    - Clean prompt (Python): `def add(a, b)` -> expected next token `:`
    - Corrupted prompt (JS): `function add(a, b)` -> expected next token ` {`
    - T1: Keyword prompts (used for discovery)
    - T2: Held-out new function names and argument lists
    - T3: No `def` or `function`; language signalled by imports/const style
    """
    t1_signatures = [
        "add(a, b)",
        "sub(x, y)",
        "mul(a, b)",
        "div(x, y)",
        "load(path)",
        "save(path)",
        "read(file)",
        "open(name)",
        "parse(text)",
        "clean(data)",
        "sort(items)",
        "find(key)",
        "push(val)",
        "pop(arr)",
        "run(cmd)",
        "stop(job)",
        "init(cfg)",
        "reset(state)",
        "check(flag)",
        "count(rows)",
    ]
    t1_pairs = [
        {
            "id": f"t1-{idx + 1:02d}",
            "clean": f"def {sig}",
            "corrupted": f"function {sig}",
        }
        for idx, sig in enumerate(t1_signatures)
    ]

    t2_signatures = [
        "compute(left, right)",
        "merge(first, second)",
        "split(line, sep)",
        "clamp(val, low, high)",
        "scale(vec, factor)",
        "encode(msg, key)",
        "decode(buf, key)",
        "fetch(url, timeout)",
        "render(view, props)",
        "update(node, next)",
        "remove(list, idx)",
        "insert(tree, item)",
        "format(num, width)",
        "filter(rows, pred)",
        "reduce(arr, acc)",
        "search(grid, goal)",
        "connect(host, port)",
        "publish(topic, msg)",
        "verify(hash, salt)",
        "export(doc, dest)",
    ]
    t2_pairs = [
        {
            "id": f"t2-{idx + 1:02d}",
            "clean": f"def {sig}",
            "corrupted": f"function {sig}",
        }
        for idx, sig in enumerate(t2_signatures)
    ]

    # T3: No `def` or `function` — equal token length (7 tokens each) on both Pythia and GPT-2
    t3_raw = [
        ("import os as m\nclass Box", "const m = 1\nclass Box"),
        ("import sys as s\nclass Node", "const s = 1\nclass Node"),
        ("import math as m\nclass Vec", "const m = 2\nclass Vec"),
        ("import json as j\nclass Store", "const j = 1\nclass Store"),
        ("import time as t\nclass Clock", "const t = 1\nclass Clock"),
        ("import re as r\nclass Lexer", "const r = 1\nclass Lexer"),
        ("import http as c\nclass Table", "const c = 1\nclass Table"),
        ("import io as f\nclass Stream", "const f = 1\nclass Stream"),
        ("import random as u\nclass Token", "const u = 1\nclass Token"),
        ("import copy as p\nclass Graph", "const p = 1\nclass Graph"),
        ("import glob as g\nclass Index", "const g = 1\nclass Index"),
        ("import stat as a\nclass Entry", "const a = 1\nclass Entry"),
    ]
    t3_pairs = [
        {
            "id": f"t3-{idx + 1:02d}",
            "clean": clean,
            "corrupted": corrupted,
        }
        for idx, (clean, corrupted) in enumerate(t3_raw)
    ]

    return BehaviourSpec(
        id="python-vs-js-punctuation",
        name="Python vs JS punctuation (unaligned boundary)",
        clean_target=":",
        corrupted_target=" {",
        metric="logit_diff",
        pairs_by_tier={"T1": t1_pairs, "T2": t2_pairs, "T3": t3_pairs},
    )


def python_vs_js_punctuation_bpe_behaviour() -> BehaviourSpec:
    """BPE-aligned Python vs JS punctuation behaviour.

    In both Pythia and GPT-2 BPE tokenizers, `def add(a, b):` merges `)` and `:` into
    a single token `):`. Cutting right before `)` aligns with real BPE boundaries:
    - Clean prompt (Python): `def add(a, b` -> expected next token `):`
    - Corrupted prompt (JS): `function add(a, b` -> expected next token `){`
    - T1: 20 keyword pairs (discovery)
    - T2: 20 held-out new function names and argument lists
    - T3: 12 keyword-free pairs (`import ... as ...\\nif (...` vs `const ... = ...\\nif (...`)
    """
    base = python_vs_js_punctuation_behaviour()
    t1_bpe = [
        {
            "id": p["id"],
            "clean": p["clean"].rstrip(")"),
            "corrupted": p["corrupted"].rstrip(")"),
        }
        for p in base.pairs_by_tier["T1"]
    ]
    t2_bpe = [
        {
            "id": p["id"],
            "clean": p["clean"].rstrip(")"),
            "corrupted": p["corrupted"].rstrip(")"),
        }
        for p in base.pairs_by_tier["T2"]
    ]
    t3_raw = [
        ("import os as m\nif (ready", "const m = 1\nif (ready"),
        ("import sys as s\nif (valid", "const s = 1\nif (valid"),
        ("import math as m\nif (x > 0", "const m = 2\nif (x > 0"),
        ("import json as j\nif (found", "const j = 1\nif (found"),
        ("import time as t\nif (done", "const t = 1\nif (done"),
        ("import re as r\nif (match", "const r = 1\nif (match"),
        ("import http as c\nif (ok", "const c = 1\nif (ok"),
        ("import io as f\nif (open", "const f = 1\nif (open"),
        ("import random as u\nif (flag", "const u = 1\nif (flag"),
        ("import copy as p\nif (same", "const p = 1\nif (same"),
        ("import glob as g\nif (empty", "const g = 1\nif (empty"),
        ("import stat as a\nif (active", "const a = 1\nif (active"),
    ]
    t3_bpe = [
        {"id": f"t3-{idx + 1:02d}", "clean": c, "corrupted": x}
        for idx, (c, x) in enumerate(t3_raw)
    ]

    return BehaviourSpec(
        id="python-vs-js-punctuation-bpe",
        name="Python vs JS punctuation (BPE-aligned)",
        clean_target="):",
        corrupted_target="){",
        metric="logit_diff",
        pairs_by_tier={"T1": t1_bpe, "T2": t2_bpe, "T3": t3_bpe},
    )
