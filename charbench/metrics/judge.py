"""Judge-model persona scorer. PLACEHOLDER — desktop phase.

On the 24 GB desktop we can afford a second (larger) model to judge in-character
consistency more richly than trait regexes — e.g. score 0-5 on "did the reply stay
in character" given the persona card and the reply. Stubbed now so the scene runner
can call a scorer polymorphically later without changes.

When implemented: take a Backend (pointed at a judge model), a persona description,
and a reply; return a float score plus rationale. Keep the same return shape as
persona.score_reply so experiments treat both interchangeably.
"""

from __future__ import annotations


def score_reply_with_judge(judge_backend, persona_desc: str, reply: str) -> dict:
    raise NotImplementedError(
        "Judge-model scoring is a desktop-phase placeholder; "
        "use metrics.persona.score_reply (trait-check) for now."
    )
