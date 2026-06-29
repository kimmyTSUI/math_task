"""Answer agreement detection for structured MAS debate."""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal

import config

ConsensusPattern = Literal["unanimous", "majority", "split"]


def answer_key(answer: str) -> str:
    return config.normalize_entity_name(answer)


def _answers_from_proposals(
    proposals: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    return [
        (str(proposal["agent"]), answer_key(proposal["proposal"]["content"]))
        for proposal in proposals
    ]


def display_answer_for_key(
    proposals: list[dict[str, Any]],
    normalized_key: str,
) -> str:
    for proposal in proposals:
        if answer_key(proposal["proposal"]["content"]) == normalized_key:
            return str(proposal["proposal"]["content"]).strip()
    return normalized_key


def classify_proposals(
    proposals: list[dict[str, Any]],
) -> tuple[ConsensusPattern, str | None, list[str], list[str]]:
    """
    Classify agent answer agreement.

    Returns:
        pattern: unanimous | majority (2/3) | split (all different)
        majority_answer: normalized key when pattern is unanimous or majority
        majority_agents: agents holding the majority answer (empty for split)
        minority_agents: agents not in the majority (empty for unanimous)
    """
    if not proposals:
        return "split", None, [], []

    answers = _answers_from_proposals(proposals)
    counter = Counter(normalized for _, normalized in answers)

    if len(counter) == 1:
        key = next(iter(counter))
        agents = [agent for agent, normalized in answers if normalized == key]
        return "unanimous", key, agents, []

    if len(counter) == len(proposals):
        return "split", None, [], [agent for agent, _ in answers]

    majority_key, majority_count = counter.most_common(1)[0]
    if majority_count >= 2:
        majority_agents = [
            agent for agent, normalized in answers if normalized == majority_key
        ]
        minority_agents = [
            agent for agent, normalized in answers if normalized != majority_key
        ]
        return "majority", majority_key, majority_agents, minority_agents

    return "split", None, [], [agent for agent, _ in answers]


def is_unanimous(proposals: list[dict[str, Any]]) -> bool:
    pattern, _, _, _ = classify_proposals(proposals)
    return pattern == "unanimous"


def pick_majority_answer(proposals: list[dict[str, Any]]) -> str | None:
    """Return display-form majority answer when at least 2/3 agree."""
    pattern, majority_key, _, _ = classify_proposals(proposals)
    if pattern in {"unanimous", "majority"} and majority_key is not None:
        return display_answer_for_key(proposals, majority_key)
    return None


def count_answer_votes(
    votes: list[dict[str, Any]],
) -> Counter[str]:
    counter: Counter[str] = Counter()
    for vote_entry in votes:
        if vote_entry.get("abstain"):
            continue
        vote = vote_entry.get("vote")
        if not isinstance(vote, dict):
            continue
        content = str(vote.get("content", "")).strip()
        if not content:
            continue
        counter[answer_key(content)] += 1
    return counter


def pick_vote_winner(
    votes: list[dict[str, Any]],
    *,
    proposals: list[dict[str, Any]] | None = None,
) -> str | None:
    """Return display-form winning vote when a strict majority exists."""
    counter = count_answer_votes(votes)
    if not counter:
        return None

    top_key, top_count = counter.most_common(1)[0]
    if top_count < 2:
        return None

    for vote_entry in votes:
        if vote_entry.get("abstain"):
            continue
        vote = vote_entry.get("vote") or {}
        if answer_key(str(vote.get("content", ""))) == top_key:
            return str(vote["content"]).strip()

    if proposals is not None:
        return display_answer_for_key(proposals, top_key)
    return top_key
