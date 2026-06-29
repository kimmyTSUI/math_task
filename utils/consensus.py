"""Consensus detection and fallback for real multi-agent debate."""

from __future__ import annotations

from collections import Counter
from typing import Any

import config
from utils.guess_rules import aggregate_agent_top5_lists, merge_aliases_within_distribution


def _action_key(action: dict[str, str]) -> tuple[str, str]:
    return (
        action["type"].strip().upper(),
        config.normalize_action_content(action["type"], action["content"]),
    )


def count_votes(votes: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    counter: Counter[tuple[str, str]] = Counter()
    for vote_entry in votes:
        if vote_entry.get("abstain"):
            continue
        vote = vote_entry.get("vote")
        if not isinstance(vote, dict):
            continue
        action_type = str(vote.get("type", "")).strip().upper()
        content = str(vote.get("content", "")).strip()
        if action_type not in {"GUESS", "QUESTION"} or not content:
            continue
        counter[_action_key({"type": action_type, "content": content})] += 1
    return counter


def detect_consensus(
    votes: list[dict[str, Any]],
    *,
    num_agents: int = config.NUM_MAS_AGENTS,
) -> dict[str, Any] | None:
    """
    Strong consensus: unanimous, or 2/3 majority on the same action.
    Returns final_action dict or None.
    """
    valid_votes = [
        vote_entry
        for vote_entry in votes
        if not vote_entry.get("abstain")
        and isinstance(vote_entry.get("vote"), dict)
        and vote_entry["vote"].get("content")
    ]
    if len(valid_votes) < 2:
        return None

    counter = count_votes(votes)
    if not counter:
        return None

    (action_type, norm_content), top_count = counter.most_common(1)[0]

    if top_count == num_agents:
        rule = "unanimous"
    elif top_count >= 2:
        rule = "majority_2_3"
    else:
        return None

    display_content = norm_content
    for vote_entry in valid_votes:
        vote = vote_entry["vote"]
        if _action_key(vote) == (action_type, norm_content):
            display_content = str(vote["content"]).strip()
            break

    return {
        "type": action_type,
        "content": display_content,
        "consensus_rule": rule,
        "vote_counts": {f"{key[0]}:{key[1]}": value for key, value in counter.items()},
    }


def _recover_vote_display(
    votes: list[dict[str, Any]],
    action_type: str,
    norm_content: str,
) -> str:
    for vote_entry in votes:
        if vote_entry.get("abstain"):
            continue
        vote = vote_entry.get("vote") or {}
        if _action_key(vote) == (action_type, norm_content):
            return str(vote.get("content", norm_content)).strip()
    return norm_content


def collect_question_candidates(
    *,
    proposals: list[dict[str, Any]],
    transcript_entries: list[dict[str, Any]],
    votes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a scored question list from proposals, debate, and votes."""
    scores: dict[str, float] = {}

    def bump(question: str, score: float) -> None:
        normalized = question.strip()
        if not normalized:
            return
        key = config.normalize_action_content("QUESTION", normalized)
        scores[key] = scores.get(key, 0.0) + score

    for proposal in proposals:
        if proposal["proposal"]["type"] == "QUESTION":
            bump(proposal["proposal"]["content"], 1.0)

    for entry in transcript_entries:
        if entry.get("utterance_type") == "POSITION" and entry.get("position") == "QUESTION":
            bump(str(entry.get("content", "")), 1.5)
        revised = entry.get("revised_proposal")
        if isinstance(revised, dict) and revised.get("type") == "QUESTION":
            bump(str(revised.get("content", "")), 2.0)

    for vote_entry in votes:
        if vote_entry.get("abstain"):
            continue
        vote = vote_entry.get("vote") or {}
        if vote.get("type") == "QUESTION":
            bump(str(vote.get("content", "")), 3.0)

    display: dict[str, str] = {}
    for proposal in proposals:
        if proposal["proposal"]["type"] == "QUESTION":
            question = proposal["proposal"]["content"].strip()
            display[config.normalize_action_content("QUESTION", question)] = question
    for entry in transcript_entries:
        if entry.get("utterance_type") == "POSITION" and entry.get("position") == "QUESTION":
            question = str(entry.get("content", "")).strip()
            display[config.normalize_action_content("QUESTION", question)] = question
        revised = entry.get("revised_proposal")
        if isinstance(revised, dict) and revised.get("type") == "QUESTION":
            question = str(revised.get("content", "")).strip()
            display[config.normalize_action_content("QUESTION", question)] = question
    for vote_entry in votes:
        vote = vote_entry.get("vote") or {}
        if vote.get("type") == "QUESTION":
            question = str(vote.get("content", "")).strip()
            display[config.normalize_action_content("QUESTION", question)] = question

    ranking = [
        {"question": display.get(key, key), "score": score}
        for key, score in scores.items()
    ]
    ranking.sort(key=lambda item: item["score"], reverse=True)
    return ranking


def pick_question(
    *,
    history_has_asked: Any,
    question_ranking: list[dict[str, Any]],
    proposals: list[dict[str, Any]],
    candidate_distribution: list[dict[str, Any]],
) -> str:
    for item in question_ranking:
        question = str(item["question"]).strip()
        if question and not history_has_asked(question):
            return question

    for proposal in proposals:
        if proposal["proposal"]["type"] != "QUESTION":
            continue
        question = proposal["proposal"]["content"].strip()
        if question and not history_has_asked(question):
            return question

    if question_ranking:
        return str(question_ranking[0]["question"]).strip()

    if candidate_distribution:
        return f"Is the hidden entity {candidate_distribution[0]['name']}?"

    return "Is it a living thing?"


def apply_fallback(
    *,
    debate_type: str,
    proposals: list[dict[str, Any]],
    transcript_entries: list[dict[str, Any]],
    votes: list[dict[str, Any]],
    history_has_asked: Any,
) -> dict[str, Any]:
    """Rule-based fallback when vote consensus is not reached."""
    agent_top5 = [proposal["top5_candidates"] for proposal in proposals]
    candidate_distribution = merge_aliases_within_distribution(
        aggregate_agent_top5_lists(agent_top5)
    )
    question_ranking = collect_question_candidates(
        proposals=proposals,
        transcript_entries=transcript_entries,
        votes=votes,
    )

    if debate_type == config.DEBATE_TYPE_QUESTION:
        question = pick_question(
            history_has_asked=history_has_asked,
            question_ranking=question_ranking,
            proposals=proposals,
            candidate_distribution=candidate_distribution,
        )
        return {
            "type": "QUESTION",
            "content": question,
            "consensus_rule": "fallback_question_debate",
        }

    counter = count_votes(votes)
    guess_votes = [
        (key, count) for key, count in counter.items() if key[0] == "GUESS"
    ]
    if guess_votes:
        guess_votes.sort(key=lambda item: item[1], reverse=True)
        (action_type, norm_content), _ = guess_votes[0]
        display = _recover_vote_display(votes, action_type, norm_content)
        return {
            "type": "GUESS",
            "content": display,
            "consensus_rule": "fallback_vote_plurality",
        }

    if candidate_distribution:
        return {
            "type": "GUESS",
            "content": str(candidate_distribution[0]["name"]).strip(),
            "consensus_rule": "fallback_candidate_distribution",
        }

    if proposals:
        return {
            "type": "GUESS",
            "content": str(proposals[0]["proposal"]["content"]).strip(),
            "consensus_rule": "fallback_first_proposal",
        }

    raise RuntimeError("No fallback answer available for guess debate")
