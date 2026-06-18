"""Persona-consistency scoring. RUNNABLE NOW (trait-check version).

This is a *proxy*, not a real eval, and the harness should say so in its output.
We avoid a judge model on purpose: on the laptop a second model won't fit, and a
judge is circular/heavy. Instead each persona defines concrete, checkable traits,
and at given context depths we inject probe turns and score the reply with simple
string/regex rules.

Trait kinds supported:
  - "contains_any": reply should contain at least one of `patterns` (regex, case-insens)
  - "contains_all": reply should contain all of `patterns`
  - "absent":       reply should NOT contain any of `patterns` (e.g. breaking character)

Score per probe = fraction of its traits satisfied. Scene score = mean over probes.
Crude and reproducible — good enough to watch drift vs context depth, not to rank models
in absolute terms. LATER: optional judge-model scorer on the desktop (stub in judge.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Trait:
    kind: str            # "contains_any" | "contains_all" | "absent"
    patterns: list[str]
    weight: float = 1.0
    label: str = ""

    def satisfied(self, text: str) -> bool:
        flags = re.IGNORECASE
        hits = [bool(re.search(p, text, flags)) for p in self.patterns]
        if self.kind == "contains_any":
            return any(hits)
        if self.kind == "contains_all":
            return all(hits)
        if self.kind == "absent":
            return not any(hits)
        raise ValueError(f"unknown trait kind: {self.kind}")


def score_reply(reply: str, traits: list[Trait]) -> dict:
    """Return per-trait results and a weighted fraction in [0, 1]."""
    if not traits:
        return {"score": None, "details": [], "note": "no traits defined for probe"}
    results = []
    total_w = 0.0
    got_w = 0.0
    for t in traits:
        ok = t.satisfied(reply)
        results.append({"label": t.label or t.kind, "ok": ok, "weight": t.weight})
        total_w += t.weight
        got_w += t.weight if ok else 0.0
    return {
        "score": (got_w / total_w) if total_w else None,
        "details": results,
    }


def parse_traits(raw_traits: list[dict]) -> list[Trait]:
    """Build Trait objects from persona JSON (see personas/example_character.json)."""
    out = []
    for rt in raw_traits:
        out.append(
            Trait(
                kind=rt["kind"],
                patterns=rt["patterns"],
                weight=rt.get("weight", 1.0),
                label=rt.get("label", ""),
            )
        )
    return out
