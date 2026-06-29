"""Multi-agent debate (MASDebate) player for 20 Questions."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import config
from agents.singleAgent import _build_solve_result
from agents.llm_client import LLMClient
from prompts.masPrompt import (
    agent_system_prompt,
    agent_user_prompt,
    debate_system_prompt,
    debate_user_prompt,
)
from prompts.masPrompt_geometry import (
    agent_update_system_prompt as geometry_agent_update_system_prompt,
    agent_update_user_prompt as geometry_agent_update_user_prompt,
    agent_system_prompt as geometry_agent_system_prompt,
    agent_user_prompt as geometry_agent_user_prompt,
    debate_system_prompt as geometry_debate_system_prompt,
    debate_user_prompt as geometry_debate_user_prompt,
)
from prompts.masPrompt_mathverse_mc import (
    agent_update_system_prompt as mathverse_mc_agent_update_system_prompt,
    agent_update_user_prompt as mathverse_mc_agent_update_user_prompt,
    agent_system_prompt as mathverse_mc_agent_system_prompt,
    agent_user_prompt as mathverse_mc_agent_user_prompt,
    debate_system_prompt as mathverse_mc_debate_system_prompt,
    debate_user_prompt as mathverse_mc_debate_user_prompt,
)
from prompts.masPrompt_person import (
    agent_system_prompt as person_agent_system_prompt,
    agent_user_prompt as person_agent_user_prompt,
    debate_system_prompt as person_debate_system_prompt,
    debate_user_prompt as person_debate_user_prompt,
)
from prompts.real_debate_prompt_geometry import (
    GUESS_ONLY_CONSTRAINT as geometry_guess_constraint,
    debate_system_prompt as geometry_real_debate_system,
    position_user_prompt as geometry_position_user,
    response_user_prompt as geometry_response_user,
    vote_user_prompt as geometry_vote_user,
)
from prompts.real_debate_prompt_mathverse_mc import (
    GUESS_ONLY_CONSTRAINT as mathverse_mc_guess_constraint,
    debate_system_prompt as mathverse_mc_real_debate_system,
    position_user_prompt as mathverse_mc_position_user,
    response_user_prompt as mathverse_mc_response_user,
    vote_user_prompt as mathverse_mc_vote_user,
)
from prompts.structured_debate_prompt_geometry import (
    challenge_system_prompt as geometry_challenge_system,
    challenge_user_prompt as geometry_challenge_user,
    final_vote_system_prompt as geometry_final_vote_system,
    final_vote_user_prompt as geometry_final_vote_user,
    full_discussion_system_prompt as geometry_full_discussion_system,
    full_discussion_user_prompt as geometry_full_discussion_user,
    silent_update_system_prompt as geometry_silent_update_system,
    silent_update_user_prompt as geometry_silent_update_user,
)
from prompts.structured_debate_prompt_mathverse_mc import (
    challenge_system_prompt as mathverse_mc_challenge_system,
    challenge_user_prompt as mathverse_mc_challenge_user,
    final_vote_system_prompt as mathverse_mc_final_vote_system,
    final_vote_user_prompt as mathverse_mc_final_vote_user,
    full_discussion_system_prompt as mathverse_mc_full_discussion_system,
    full_discussion_user_prompt as mathverse_mc_full_discussion_user,
    silent_update_system_prompt as mathverse_mc_silent_update_system,
    silent_update_user_prompt as mathverse_mc_silent_update_user,
)
from utils.answer_consensus import (
    classify_proposals,
    display_answer_for_key,
    is_unanimous,
    pick_majority_answer,
    pick_vote_winner,
)
from utils.consensus import apply_fallback, detect_consensus
from utils.guess_rules import aggregate_agent_top5_lists, merge_aliases_within_distribution
from utils.history import GameHistory
from utils.parser import (
    ParseError,
    parse_agent_proposal,
    parse_challenge_explanation,
    parse_debate_state,
    parse_full_discussion_explanation,
    parse_position,
    parse_response,
    parse_vote,
    truncate_words,
)
from utils.transcript import DebateTranscript

DEBATE_TYPE_QUESTION = config.DEBATE_TYPE_QUESTION
DEBATE_TYPE_GUESS = config.DEBATE_TYPE_GUESS


def _guess_only_mode() -> bool:
    return config.MAS_GUESS_ONLY


def _use_real_debate() -> bool:
    return _guess_only_mode() and config.MAS_DEBATE_MODE == "real"


def _use_coordinator_guess_debate() -> bool:
    return _guess_only_mode() and config.MAS_DEBATE_MODE == "coordinator"


def _use_structured_debate() -> bool:
    return _guess_only_mode() and config.MAS_DEBATE_MODE == "structured"


def _structured_debate_prompts_for_sample(
    sample_id: str,
) -> tuple[str, str, str, str, str, str, str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return (
            mathverse_mc_challenge_system,
            mathverse_mc_challenge_user,
            mathverse_mc_full_discussion_system,
            mathverse_mc_full_discussion_user,
            mathverse_mc_silent_update_system,
            mathverse_mc_silent_update_user,
            mathverse_mc_final_vote_system,
            mathverse_mc_final_vote_user,
        )
    return (
        geometry_challenge_system,
        geometry_challenge_user,
        geometry_full_discussion_system,
        geometry_full_discussion_user,
        geometry_silent_update_system,
        geometry_silent_update_user,
        geometry_final_vote_system,
        geometry_final_vote_user,
    )


def _coordinator_broadcast_challenge(
    *,
    majority_answer: str,
    majority_agents: list[str],
    minority_explanation: dict[str, Any],
) -> str:
    """Rule-based coordinator relay — no correctness judgment."""
    minority_agent = minority_explanation["agent"]
    minority_answer = minority_explanation["answer"]
    lines = [
        f"Agent {minority_agent} disagrees with the majority answer ({majority_answer}).",
        f"Agent {minority_agent}'s answer: {minority_answer}.",
        f"Why they disagree: {minority_explanation.get('disagreement_reason', '')}",
        (
            "Where the majority answer may be wrong: "
            f"{minority_explanation.get('majority_weakness', '')}"
        ),
        f"Key basis for their answer: {minority_explanation.get('key_basis', '')}",
        (
            f"This message is relayed to agents {', '.join(majority_agents)} only. "
            "The coordinator does not judge which side is correct."
        ),
    ]
    return "\n".join(line for line in lines if line.strip())


def _coordinator_broadcast_full(explanations: list[dict[str, Any]]) -> str:
    """Rule-based coordinator relay for full discussion — no correctness judgment."""
    lines = [
        "All three agents gave different answers. Below are their positions "
        "(coordinator relays only; no judgment on correctness):"
    ]
    for item in explanations:
        lines.append(f"\nAgent {item['agent']} (answer: {item['answer']}):")
        lines.append(f"- Why this answer: {item.get('why_this_answer', '')}")
        lines.append(f"- Where others may be wrong: {item.get('others_weakness', '')}")
        lines.append(f"- Key basis: {item.get('key_basis', '')}")
    return "\n".join(lines)


def _discussion_from_structured_round(
    *,
    pattern: str,
    explanations: list[dict[str, Any]],
    coordinator_broadcast: str,
) -> list[dict[str, str]]:
    discussion: list[dict[str, str]] = []
    for item in explanations:
        if pattern == "majority":
            content = (
                f"Disagrees: {item.get('disagreement_reason', '')} | "
                f"Majority weakness: {item.get('majority_weakness', '')} | "
                f"Basis: {item.get('key_basis', '')}"
            )
        else:
            content = (
                f"Why: {item.get('why_this_answer', '')} | "
                f"Others weakness: {item.get('others_weakness', '')} | "
                f"Basis: {item.get('key_basis', '')}"
            )
        discussion.append(
            {
                "agent": str(item["agent"]),
                "position": "GUESS",
                "content": truncate_words(content),
            }
        )
    discussion.append(
        {
            "agent": "Coordinator",
            "position": "GUESS",
            "content": truncate_words(coordinator_broadcast, max_words=80),
        }
    )
    return discussion


def _real_debate_prompts_for_sample(sample_id: str) -> tuple[str, str, str, str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return (
            mathverse_mc_real_debate_system,
            mathverse_mc_position_user,
            mathverse_mc_response_user,
            mathverse_mc_vote_user,
            mathverse_mc_guess_constraint,
        )
    if sample_id.startswith("geometry_"):
        return (
            geometry_real_debate_system,
            geometry_position_user,
            geometry_response_user,
            geometry_vote_user,
            geometry_guess_constraint,
        )
    return (
        geometry_real_debate_system,
        geometry_position_user,
        geometry_response_user,
        geometry_vote_user,
        geometry_guess_constraint,
    )


def _discussion_from_phase_logs(phase_logs: list[dict[str, Any]]) -> list[dict[str, str]]:
    discussion: list[dict[str, str]] = []
    for log in phase_logs:
        utterance = log.get("utterance")
        if utterance is None:
            continue
        agent = str(log.get("agent", "?"))
        phase = str(log.get("phase", ""))
        if phase == "POSITION":
            discussion.append(
                {
                    "agent": agent,
                    "position": "GUESS",
                    "content": str(utterance.get("content", "")).strip(),
                }
            )
        elif phase == "RESPONSE":
            discussion.append(
                {
                    "agent": agent,
                    "position": "GUESS",
                    "content": str(utterance.get("content", "")).strip(),
                }
            )
        elif phase == "VOTE" and not utterance.get("abstain"):
            vote = utterance.get("vote") or {}
            discussion.append(
                {
                    "agent": agent,
                    "position": "GUESS",
                    "content": f"VOTE: {vote.get('content', '')}",
                }
            )
    return discussion


def _apply_debate_revisions(
    proposals: list[dict[str, Any]],
    transcript_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    proposal_by_agent = {proposal["agent"]: copy.deepcopy(proposal) for proposal in proposals}
    for entry in transcript_entries:
        if entry.get("utterance_type") != "RESPONSE":
            continue
        revised = entry.get("revised_proposal")
        if not isinstance(revised, dict) or revised.get("type") != "GUESS":
            continue
        content = str(revised.get("content", "")).strip()
        if not content:
            continue
        agent = entry.get("agent")
        if agent not in proposal_by_agent:
            continue
        proposal = proposal_by_agent[agent]
        top5 = entry.get("top5_candidates") or proposal.get("top5_candidates") or []
        if top5:
            merged = merge_aliases_within_distribution(top5)
            probability = float(merged[0]["probability"]) if merged else 0.0
        else:
            probability = float(proposal.get("top1", {}).get("probability", 0.0))
        proposal["proposal"] = {"type": "GUESS", "content": content}
        proposal["top5_candidates"] = [{"name": content, "probability": probability}]
        proposal["top1"] = {"name": content, "probability": probability}

    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]:
        if name in proposal_by_agent:
            ordered.append(proposal_by_agent[name])
            seen.add(name)
    for proposal in proposals:
        agent = proposal.get("agent")
        if agent not in seen:
            ordered.append(proposal_by_agent.get(agent, proposal))
    return ordered


def _update_prompts_for_sample(sample_id: str) -> tuple[str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return (
            mathverse_mc_agent_update_system_prompt,
            mathverse_mc_agent_update_user_prompt,
        )
    if sample_id.startswith("geometry_"):
        return (
            geometry_agent_update_system_prompt,
            geometry_agent_update_user_prompt,
        )
    return (
        geometry_agent_update_system_prompt,
        geometry_agent_update_user_prompt,
    )


def _format_round_discussion(discussion: list[dict[str, str]]) -> str:
    if not discussion:
        return "No discussion this round."
    return "\n".join(
        f"- Agent {item['agent']}: {item['content']}" for item in discussion
    )


def _normalize_answer_key(answer: str) -> str:
    return str(answer or "").strip().lower()


def _has_team_consensus(proposals: list[dict[str, Any]]) -> bool:
    if not proposals:
        return False
    answers = [_normalize_answer_key(proposal["proposal"]["content"]) for proposal in proposals]
    if len(set(answers)) == 1:
        return True
    answer_counts: dict[str, int] = {}
    for answer in answers:
        answer_counts[answer] = answer_counts.get(answer, 0) + 1
    majority_needed = (len(proposals) * 2 + 2) // 3
    return max(answer_counts.values()) >= majority_needed


def _team_final_from_proposals(proposals: list[dict[str, Any]]) -> dict[str, str]:
    return _finalize_from_revised(proposals)


def _shared_state_from_proposals(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    return _initial_debate_state(proposals)


def _build_guess_only_solve_log(
    *,
    initial_proposals: list[dict[str, Any]],
    final_proposals: list[dict[str, Any]],
    debate_logs: list[dict[str, Any]],
    final_action: dict[str, str],
    fallback_used: bool,
) -> dict[str, Any]:
    initial_agent_answers = _agent_answers_from_proposals(initial_proposals)
    final_agent_answers = _agent_answers_from_proposals(final_proposals)
    initial_shared_answer = _shared_answer_from_candidates(
        _initial_debate_state(initial_proposals)["candidate_distribution"]
    )
    final_shared_answer = _shared_answer_from_candidates(
        aggregate_agent_top5_lists(
            [proposal["top5_candidates"] for proposal in final_proposals]
        )
    )
    last_debate_shared = (
        debate_logs[-1]["after"]["shared_answer"] if debate_logs else None
    )
    return {
        "flow": "solve -> debate -> final",
        "solve": {
            "agent_answers": initial_agent_answers,
            "shared_answer": initial_shared_answer,
        },
        "debate_rounds": debate_logs,
        "final": {
            "agent_answers": final_agent_answers,
            "shared_answer": final_shared_answer,
            "agent_answer_changes": _agent_answer_changes(
                initial_agent_answers,
                final_agent_answers,
            ),
        },
        "transitions": {
            "solve_to_debate_round_1_shared": _answer_change(
                initial_shared_answer,
                debate_logs[0]["before"]["shared_answer"] if debate_logs else None,
            ),
            "solve_to_debate_round_1_agents": _agent_answer_changes(
                initial_agent_answers,
                debate_logs[0]["before"]["agent_answers"] if debate_logs else [],
            ),
            "debate_to_final_shared": _answer_change(
                last_debate_shared,
                final_shared_answer,
            ),
            "debate_to_final_agents": _agent_answer_changes(
                initial_agent_answers,
                final_agent_answers,
            ),
            "final_action": _answer_change(
                final_shared_answer,
                {
                    "answer": final_action["content"],
                    "probability": (
                        final_shared_answer["probability"]
                        if final_shared_answer is not None
                        else 1.0
                    ),
                },
            ),
        },
        "fallback_used": fallback_used,
        "final_action": final_action,
    }


def _prompts_for_sample(sample_id: str) -> tuple[str, str, str, str]:
    if sample_id.startswith("geometry_mathverse_mc_"):
        return (
            mathverse_mc_agent_system_prompt,
            mathverse_mc_agent_user_prompt,
            mathverse_mc_debate_system_prompt,
            mathverse_mc_debate_user_prompt,
        )
    if sample_id.startswith("geometry_"):
        return (
            geometry_agent_system_prompt,
            geometry_agent_user_prompt,
            geometry_debate_system_prompt,
            geometry_debate_user_prompt,
        )
    if sample_id.startswith("person_") or sample_id.startswith("celebs_"):
        return (
            person_agent_system_prompt,
            person_agent_user_prompt,
            person_debate_system_prompt,
            person_debate_user_prompt,
        )
    return (
        agent_system_prompt,
        agent_user_prompt,
        debate_system_prompt,
        debate_user_prompt,
    )


@dataclass(frozen=True)
class MASAgent:
    name: str
    llm_client: LLMClient


async def _run_single_agent_async(
    debate: MASDebate,
    agent: MASAgent,
    agent_fn: Callable[..., dict[str, Any] | None],
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one agent LLM call in a worker thread."""
    try:
        response = await asyncio.to_thread(agent_fn, agent, *args, **kwargs)
        return {
            "agent_name": agent.name,
            "response": response,
        }
    except Exception as exc:  # noqa: BLE001 - record per-agent failures
        return {
            "agent_name": agent.name,
            "response": None,
            "error": str(exc),
        }


async def _run_agents_parallel(
    debate: MASDebate,
    agents: list[MASAgent],
    agent_fn: Callable[..., dict[str, Any] | None],
    *,
    history: GameHistory | None = None,
    per_agent_kwargs: list[dict[str, Any]] | None = None,
    shared_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run independent per-agent LLM calls concurrently."""
    history_snapshot = copy.deepcopy(history) if history is not None else None
    shared_kwargs = shared_kwargs or {}
    tasks = []
    for index, agent in enumerate(agents):
        kwargs = dict(shared_kwargs)
        if per_agent_kwargs is not None:
            kwargs.update(per_agent_kwargs[index])
        args: tuple[Any, ...] = ()
        if history_snapshot is not None:
            args = (history_snapshot,)
        tasks.append(
            _run_single_agent_async(debate, agent, agent_fn, *args, **kwargs)
        )
    return await asyncio.gather(*tasks)


def _responses_from_agent_outputs(
    agent_outputs: list[dict[str, Any]],
) -> list[dict[str, Any] | None]:
    return [output["response"] for output in agent_outputs]


def _normalize_question_text(question: str) -> str:
    return " ".join(question.strip().lower().split())


def _format_agent_proposals(proposals: list[dict[str, Any]]) -> str:
    return json.dumps(proposals, ensure_ascii=False, indent=2)


def _format_previous_attempts(_history: GameHistory) -> str:
    return "None."


def _format_debate_summary(debate_logs: list[dict[str, Any]]) -> str:
    if not debate_logs:
        return "No debate took place."

    lines: list[str] = []
    for log in debate_logs:
        lines.append(f"Round {log['round']}:")
        for item in log.get("discussion", []):
            lines.append(f"  Agent {item['agent']}: {item['content']}")
        candidates = log.get("state_update", {}).get("candidate_distribution", [])
        if candidates:
            summary = ", ".join(
                f"{candidate['name']} ({candidate['probability']:.2f})"
                for candidate in candidates[:3]
            )
            lines.append(f"  Shared belief: {summary}")
        lines.append("")
    return "\n".join(lines).strip()


def _agent_context_kwargs(
    *,
    sample_id: str,
    problem: str,
    history: GameHistory,
) -> dict[str, str]:
    return {
        "problem_text": problem or "No problem text provided.",
        "previous_attempts_text": _format_previous_attempts(history),
        "history_text": history.format_history_text(),
    }


def _agent_answer_from_proposal(proposal: dict[str, Any]) -> dict[str, Any]:
    top1 = proposal.get("top1") or proposal["top5_candidates"][0]
    return {
        "agent": proposal.get("agent"),
        "answer": str(top1["name"]).strip(),
        "probability": float(top1["probability"]),
    }


def _agent_answers_from_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_agent_answer_from_proposal(proposal) for proposal in proposals]


def _shared_answer_from_candidates(
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    merged = merge_aliases_within_distribution(candidates)
    if not merged:
        return None
    top = merged[0]
    return {
        "answer": str(top["name"]).strip(),
        "probability": float(top["probability"]),
    }


def _answer_change(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any]:
    if before is None and after is None:
        return {
            "previous_answer": None,
            "current_answer": None,
            "previous_probability": None,
            "current_probability": None,
            "changed": False,
            "answer_changed": False,
            "probability_changed": False,
        }
    if before is None:
        return {
            "previous_answer": None,
            "current_answer": after["answer"],
            "previous_probability": None,
            "current_probability": after["probability"],
            "changed": True,
            "answer_changed": True,
            "probability_changed": True,
        }
    if after is None:
        return {
            "previous_answer": before["answer"],
            "current_answer": None,
            "previous_probability": before["probability"],
            "current_probability": None,
            "changed": True,
            "answer_changed": True,
            "probability_changed": True,
        }

    answer_changed = before["answer"] != after["answer"]
    probability_changed = abs(before["probability"] - after["probability"]) > 1e-9
    return {
        "previous_answer": before["answer"],
        "current_answer": after["answer"],
        "previous_probability": before["probability"],
        "current_probability": after["probability"],
        "changed": answer_changed or probability_changed,
        "answer_changed": answer_changed,
        "probability_changed": probability_changed,
    }


def _agent_answer_changes(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    after_by_agent = {item["agent"]: item for item in after}
    changes: list[dict[str, Any]] = []
    for item in before:
        agent = item["agent"]
        revised = after_by_agent.get(agent)
        if revised is None:
            changes.append(
                {
                    "agent": agent,
                    "before": item,
                    "after": None,
                    "changed": True,
                    "answer_changed": True,
                    "probability_changed": True,
                }
            )
            continue
        delta = _answer_change(item, revised)
        changes.append(
            {
                "agent": agent,
                "before": item,
                "after": revised,
                **delta,
            }
        )
    return changes


def _finalize_from_revised(proposals: list[dict[str, Any]]) -> dict[str, str]:
    if not proposals:
        raise RuntimeError("No revised proposals available for final answer")

    aggregated = aggregate_agent_top5_lists(
        [proposal["top5_candidates"] for proposal in proposals]
    )
    if aggregated:
        return {"type": "GUESS", "content": str(aggregated[0]["name"]).strip()}
    return {"type": "GUESS", "content": str(proposals[0]["proposal"]["content"]).strip()}


def _determine_debate_type(proposals: list[dict[str, Any]]) -> str:
    if _guess_only_mode():
        return DEBATE_TYPE_GUESS
    if any(proposal["proposal"]["type"] == "GUESS" for proposal in proposals):
        return DEBATE_TYPE_GUESS
    return DEBATE_TYPE_QUESTION


def _sorted_questions(question_ranking: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(question_ranking, key=lambda item: item["score"], reverse=True)


def _initial_debate_state(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    """Seed shared state from agent proposals before the first debate round."""
    guess_count = sum(1 for proposal in proposals if proposal["proposal"]["type"] == "GUESS")
    question_count = len(proposals) - guess_count
    total = max(len(proposals), 1)

    agent_top5_lists = [proposal["top5_candidates"] for proposal in proposals]
    candidate_distribution = aggregate_agent_top5_lists(agent_top5_lists)

    question_ranking: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for proposal in proposals:
        if proposal["proposal"]["type"] != "QUESTION":
            continue
        question = proposal["proposal"]["content"].strip()
        norm = _normalize_question_text(question)
        if norm in seen_questions:
            continue
        seen_questions.add(norm)
        question_ranking.append({"question": question, "score": 1.0})

    return {
        "action_distribution": {
            "GUESS": guess_count / total,
            "QUESTION": question_count / total,
        },
        "candidate_distribution": candidate_distribution[:5],
        "question_ranking": question_ranking,
        "consensus": False,
    }


class MASDebate:
    """
    Multi-agent debate player.

    Geometry / guess-only mode (MAS_GUESS_ONLY):
    1. A/B/C agents solve independently.
    2. Debate for up to MAX_DEBATE_ROUNDS rounds.
    3. MAS_DEBATE_MODE=structured: coordinator-mediated challenge / full discussion.
       MAS_DEBATE_MODE=real: POSITION -> RESPONSE -> VOTE (full broadcast).
       MAS_DEBATE_MODE=coordinator: coordinator LLM + per-agent updates (legacy).

    Legacy 20 Questions mode (MAS_GUESS_ONLY=False):
    1. Agents propose; coordinator LLM updates shared state.
    2. Stop on consensus or fallback after max rounds.
    """

    def __init__(
        self,
        *,
        agents: list[MASAgent] | None = None,
        debate_llm_client: LLMClient | None = None,
    ) -> None:
        if agents is None:
            agents = [
                MASAgent(
                    name=name,
                    llm_client=LLMClient(
                        model=config.LLM_MODEL,
                        temperature=config.LLM_TEMPERATURE,
                    ),
                )
                for name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]
            ]
        if not agents:
            raise ValueError("MASDebate requires at least one agent")

        self.agents = agents
        self.debate_llm_client = debate_llm_client or LLMClient(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )

    def _parallel_agent_calls(
        self,
        agent_fn: Callable[..., dict[str, Any] | None],
        *,
        history: GameHistory | None = None,
        per_agent_kwargs: list[dict[str, Any]] | None = None,
        shared_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return asyncio.run(
            _run_agents_parallel(
                self,
                self.agents,
                agent_fn,
                history=history,
                per_agent_kwargs=per_agent_kwargs,
                shared_kwargs=shared_kwargs,
            )
        )

    @staticmethod
    def _apply_agent_action_rules(parsed: dict[str, Any]) -> dict[str, Any]:
        """Block GUESS when merged top1 is below threshold; never force GUESS."""
        merged_top5 = merge_aliases_within_distribution(parsed["top5_candidates"])
        top1 = merged_top5[0] if merged_top5 else parsed["top1"]
        proposal = dict(parsed["proposal"])

        if _guess_only_mode():
            proposal["type"] = "GUESS"
            if not proposal["content"]:
                proposal["content"] = str(top1["name"]).strip()
            return {
                **parsed,
                "top5_candidates": merged_top5,
                "top1": top1,
                "proposal": proposal,
            }

        if (
            proposal["type"] == "GUESS"
            and top1["probability"] < config.GUESS_CONFIDENCE_THRESHOLD
        ):
            proposal = {
                "type": "QUESTION",
                "content": f"Is the hidden entity {top1['name']}?",
            }

        return {
            **parsed,
            "top5_candidates": merged_top5,
            "top1": top1,
            "proposal": proposal,
        }

    def _agent_solve(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        image_path: str = "",
    ) -> dict[str, Any] | None:
        """Independent solve: each agent reads the problem and gives a top-1 answer."""
        agent_system, agent_user_template, _, _ = _prompts_for_sample(sample_id)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        user_prompt = agent_user_template.format(
            agent_name=agent.name,
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            parsed = parse_agent_proposal(raw, agent_name=agent.name)
            return self._apply_agent_action_rules(parsed)
        except ParseError:
            return None

    def _agent_update_after_round(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        current_proposal: dict[str, Any] | None,
        round_discussion: list[dict[str, str]],
        round_id: int,
        image_path: str = "",
    ) -> dict[str, Any] | None:
        """Optionally update an agent's answer after one debate round."""
        update_system, update_user_template = _update_prompts_for_sample(sample_id)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        current_answer = (
            current_proposal["proposal"]["content"]
            if current_proposal is not None
            else "None"
        )
        user_prompt = update_user_template.format(
            agent_name=agent.name,
            current_answer=current_answer,
            round_id=round_id,
            round_discussion=_format_round_discussion(round_discussion),
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=update_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            parsed = parse_agent_proposal(raw, agent_name=agent.name)
            return self._apply_agent_action_rules(parsed)
        except ParseError:
            return current_proposal

    def _agent_challenge_explain(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        proposals: list[dict[str, Any]],
        majority_answer: str,
        majority_agents: list[str],
        image_path: str = "",
    ) -> dict[str, Any] | None:
        challenge_system, challenge_user, _, _, _, _, _, _ = (
            _structured_debate_prompts_for_sample(sample_id)
        )
        proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
        current = proposal_by_agent.get(agent.name)
        if current is None:
            return None
        your_answer = str(current["proposal"]["content"]).strip()
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        user_prompt = challenge_user.format(
            agent_name=agent.name,
            agent_proposals=_format_agent_proposals(proposals),
            majority_answer=majority_answer,
            majority_agents=", ".join(majority_agents),
            your_answer=your_answer,
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=challenge_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            return parse_challenge_explanation(raw, agent_name=agent.name)
        except ParseError:
            return {
                "agent": agent.name,
                "answer": your_answer,
                "disagreement_reason": "I disagree with the majority answer.",
                "majority_weakness": "The majority may have missed a key detail.",
                "key_basis": f"My answer {your_answer} follows from the problem.",
            }

    def _agent_full_discussion_explain(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        proposals: list[dict[str, Any]],
        image_path: str = "",
    ) -> dict[str, Any] | None:
        _, _, full_system, full_user, _, _, _, _ = (
            _structured_debate_prompts_for_sample(sample_id)
        )
        proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
        current = proposal_by_agent.get(agent.name)
        if current is None:
            return None
        your_answer = str(current["proposal"]["content"]).strip()
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        user_prompt = full_user.format(
            agent_name=agent.name,
            agent_proposals=_format_agent_proposals(proposals),
            your_answer=your_answer,
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=full_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            return parse_full_discussion_explanation(raw, agent_name=agent.name)
        except ParseError:
            return {
                "agent": agent.name,
                "answer": your_answer,
                "why_this_answer": f"I chose {your_answer} from the problem.",
                "others_weakness": "Other answers may overlook key constraints.",
                "key_basis": f"My answer {your_answer} is best supported.",
            }

    def _agent_silent_update(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        current_proposal: dict[str, Any] | None,
        coordinator_broadcast: str,
        round_id: int,
        image_path: str = "",
    ) -> dict[str, Any] | None:
        _, _, _, _, update_system, update_user, _, _ = (
            _structured_debate_prompts_for_sample(sample_id)
        )
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        current_answer = (
            current_proposal["proposal"]["content"]
            if current_proposal is not None
            else "None"
        )
        user_prompt = update_user.format(
            agent_name=agent.name,
            current_answer=current_answer,
            coordinator_broadcast=coordinator_broadcast,
            round_id=round_id,
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=update_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            parsed = parse_agent_proposal(raw, agent_name=agent.name)
            return self._apply_agent_action_rules(parsed)
        except ParseError:
            return current_proposal

    def _agent_final_vote(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        proposals: list[dict[str, Any]],
        debate_summary: str,
        image_path: str = "",
    ) -> dict[str, Any] | None:
        *_, vote_system, vote_user = _structured_debate_prompts_for_sample(sample_id)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        user_prompt = vote_user.format(
            agent_name=agent.name,
            agent_proposals=_format_agent_proposals(proposals),
            debate_summary=debate_summary,
            **context,
        )
        raw = agent.llm_client.chat(
            system_prompt=vote_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            utterance = parse_vote(raw, agent_name=agent.name)
            return self._enforce_utterance_rules(utterance, debate_type=DEBATE_TYPE_GUESS)
        except ParseError:
            proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
            fallback = proposal_by_agent.get(agent.name)
            if fallback is None:
                return None
            return {
                "agent": agent.name,
                "utterance_type": "VOTE",
                "abstain": False,
                "vote": {
                    "type": "GUESS",
                    "content": str(fallback["proposal"]["content"]).strip(),
                },
                "top5_candidates": fallback.get("top5_candidates", []),
            }

    def _collect_independent_proposals(
        self,
        *,
        history: GameHistory,
        sample_id: str,
        problem: str,
        image_path: str = "",
    ) -> list[dict[str, Any]]:
        solve_outputs = self._parallel_agent_calls(
            self._agent_solve,
            history=history,
            shared_kwargs={
                "sample_id": sample_id,
                "problem": problem,
                "image_path": image_path,
            },
        )
        return [
            proposal
            for proposal in _responses_from_agent_outputs(solve_outputs)
            if proposal is not None
        ]

    def _run_structured_discussion(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
        problem: str,
        round_id: int,
        image_path: str = "",
    ) -> tuple[str, str, list[dict[str, Any]], list[dict[str, str]]]:
        pattern, majority_key, majority_agents, minority_agents = classify_proposals(
            proposals
        )
        explanations: list[dict[str, Any]] = []

        if pattern == "majority" and majority_key is not None:
            majority_answer = display_answer_for_key(proposals, majority_key)
            minority_agent_name = minority_agents[0]
            minority_agent = next(
                agent for agent in self.agents if agent.name == minority_agent_name
            )
            explanation = self._agent_challenge_explain(
                minority_agent,
                history,
                sample_id=sample_id,
                problem=problem,
                proposals=proposals,
                majority_answer=majority_answer,
                majority_agents=majority_agents,
                image_path=image_path,
            )
            if explanation is not None:
                explanations.append(explanation)
            coordinator_broadcast = _coordinator_broadcast_challenge(
                majority_answer=majority_answer,
                majority_agents=majority_agents,
                minority_explanation=explanation or {
                    "agent": minority_agent_name,
                    "answer": display_answer_for_key(
                        proposals,
                        _normalize_answer_key(
                            next(
                                proposal["proposal"]["content"]
                                for proposal in proposals
                                if proposal["agent"] == minority_agent_name
                            )
                        ),
                    ),
                    "disagreement_reason": "",
                    "majority_weakness": "",
                    "key_basis": "",
                },
            )
            discussion_type = "challenge"
        else:
            explain_outputs = self._parallel_agent_calls(
                self._agent_full_discussion_explain,
                history=history,
                shared_kwargs={
                    "sample_id": sample_id,
                    "problem": problem,
                    "proposals": proposals,
                    "image_path": image_path,
                },
            )
            for output in explain_outputs:
                if output["response"] is not None:
                    explanations.append(output["response"])
            coordinator_broadcast = _coordinator_broadcast_full(explanations)
            discussion_type = "full_discussion"

        discussion = _discussion_from_structured_round(
            pattern=pattern,
            explanations=explanations,
            coordinator_broadcast=coordinator_broadcast,
        )
        return discussion_type, coordinator_broadcast, explanations, discussion

    def _apply_structured_silent_updates(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
        problem: str,
        coordinator_broadcast: str,
        round_id: int,
        discussion_type: str,
        minority_agents: list[str],
        image_path: str = "",
    ) -> list[dict[str, Any]]:
        proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
        skip_update = set(minority_agents) if discussion_type == "challenge" else set()
        agents_to_update = [agent for agent in self.agents if agent.name not in skip_update]

        update_outputs: list[dict[str, Any]] = []
        if agents_to_update:
            update_outputs = asyncio.run(
                _run_agents_parallel(
                    self,
                    agents_to_update,
                    self._agent_silent_update,
                    history=copy.deepcopy(history),
                    per_agent_kwargs=[
                        {
                            "sample_id": sample_id,
                            "problem": problem,
                            "current_proposal": proposal_by_agent.get(agent.name),
                            "coordinator_broadcast": coordinator_broadcast,
                            "round_id": round_id,
                            "image_path": image_path,
                        }
                        for agent in agents_to_update
                    ],
                )
            )
        updates_by_agent = {
            output["agent_name"]: output["response"] for output in update_outputs
        }

        updated: list[dict[str, Any]] = []
        for agent in self.agents:
            fallback = proposal_by_agent.get(agent.name)
            if agent.name in skip_update:
                if fallback is not None:
                    updated.append(fallback)
                continue
            response = updates_by_agent.get(agent.name)
            if response is not None:
                updated.append(response)
            elif fallback is not None:
                updated.append(fallback)
        return updated

    def _run_structured_fallback(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
        problem: str,
        debate_logs: list[dict[str, Any]],
        image_path: str = "",
    ) -> tuple[dict[str, Any], bool]:
        majority_answer = pick_majority_answer(proposals)
        if majority_answer is not None:
            return (
                {
                    "type": "GUESS",
                    "content": majority_answer,
                    "consensus_rule": "fallback_majority_answer",
                },
                True,
            )

        debate_summary = _format_debate_summary(debate_logs)
        vote_outputs = self._parallel_agent_calls(
            self._agent_final_vote,
            history=history,
            shared_kwargs={
                "sample_id": sample_id,
                "problem": problem,
                "proposals": proposals,
                "debate_summary": debate_summary,
                "image_path": image_path,
            },
        )
        votes = [
            output["response"]
            for output in vote_outputs
            if output["response"] is not None
        ]
        vote_winner = pick_vote_winner(votes, proposals=proposals)
        if vote_winner is not None:
            return (
                {
                    "type": "GUESS",
                    "content": vote_winner,
                    "consensus_rule": "fallback_vote_majority",
                    "votes": votes,
                },
                True,
            )

        return (
            {
                "type": "GUESS",
                "content": "",
                "incomplete": True,
                "consensus_rule": "unresolved_split",
                "votes": votes,
            },
            True,
        )

    def _run_structured_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        debate_type: str,
        sample_id: str,
        problem: str = "",
        image_path: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any], bool, list[dict[str, Any]]]:
        """Structured debate: challenge on 2/3 split, full discussion on 3-way split."""
        debate_logs: list[dict[str, Any]] = []
        initial_shared_answer = _shared_answer_from_candidates(
            _initial_debate_state(proposals)["candidate_distribution"]
        )

        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            if round_id > 1:
                fresh = self._collect_independent_proposals(
                    history=history,
                    sample_id=sample_id,
                    problem=problem,
                    image_path=image_path,
                )
                if fresh:
                    proposals = fresh

            before_agent_answers = _agent_answers_from_proposals(proposals)
            before_shared_answer = _shared_answer_from_candidates(
                _initial_debate_state(proposals)["candidate_distribution"]
            )
            pattern, majority_key, majority_agents, minority_agents = classify_proposals(
                proposals
            )

            if is_unanimous(proposals):
                unanimous_answer = display_answer_for_key(
                    proposals,
                    majority_key or _normalize_answer_key(proposals[0]["proposal"]["content"]),
                )
                debate_logs.append(
                    {
                        "round": round_id,
                        "pattern": "unanimous",
                        "discussion_type": None,
                        "before": {
                            "agent_answers": before_agent_answers,
                            "shared_answer": before_shared_answer,
                        },
                        "discussion": [],
                        "after": {
                            "agent_answers": before_agent_answers,
                            "shared_answer": before_shared_answer,
                            "agent_answer_changes": [],
                            "shared_answer_change": _answer_change(
                                before_shared_answer,
                                before_shared_answer,
                            ),
                        },
                        "consensus": True,
                        "consensus_rule": "unanimous",
                    }
                )
                return (
                    debate_logs,
                    {"type": "GUESS", "content": unanimous_answer},
                    False,
                    proposals,
                )

            (
                discussion_type,
                coordinator_broadcast,
                explanations,
                discussion,
            ) = self._run_structured_discussion(
                history=history,
                proposals=proposals,
                sample_id=sample_id,
                problem=problem,
                round_id=round_id,
                image_path=image_path,
            )

            updated_proposals = self._apply_structured_silent_updates(
                history=history,
                proposals=proposals,
                sample_id=sample_id,
                problem=problem,
                coordinator_broadcast=coordinator_broadcast,
                round_id=round_id,
                discussion_type=discussion_type,
                minority_agents=minority_agents,
                image_path=image_path,
            )
            after_agent_answers = _agent_answers_from_proposals(updated_proposals)
            after_shared_answer = _shared_answer_from_candidates(
                _initial_debate_state(updated_proposals)["candidate_distribution"]
            )

            if round_id == 1:
                round_entry_reference = initial_shared_answer
            else:
                round_entry_reference = debate_logs[-1]["after"]["shared_answer"]

            post_update_unanimous = is_unanimous(updated_proposals)
            debate_logs.append(
                {
                    "round": round_id,
                    "pattern": pattern,
                    "discussion_type": discussion_type,
                    "majority_agents": majority_agents,
                    "minority_agents": minority_agents,
                    "before": {
                        "agent_answers": before_agent_answers,
                        "shared_answer": before_shared_answer,
                    },
                    "round_entry_shared_answer_change": _answer_change(
                        round_entry_reference,
                        before_shared_answer,
                    ),
                    "explanations": explanations,
                    "coordinator_broadcast": coordinator_broadcast,
                    "discussion": discussion,
                    "after": {
                        "agent_answers": after_agent_answers,
                        "shared_answer": after_shared_answer,
                        "agent_answer_changes": _agent_answer_changes(
                            before_agent_answers,
                            after_agent_answers,
                        ),
                        "shared_answer_change": _answer_change(
                            before_shared_answer,
                            after_shared_answer,
                        ),
                    },
                    "consensus": post_update_unanimous,
                    "provisional_answer": (
                        after_shared_answer["answer"]
                        if after_shared_answer is not None
                        else None
                    ),
                }
            )
            proposals = updated_proposals

            if post_update_unanimous:
                final_action = _team_final_from_proposals(proposals)
                final_action["consensus_rule"] = "unanimous_after_update"
                return debate_logs, final_action, False, proposals

        final_action, fallback_used = self._run_structured_fallback(
            history=history,
            proposals=proposals,
            sample_id=sample_id,
            problem=problem,
            debate_logs=debate_logs,
            image_path=image_path,
        )
        return debate_logs, final_action, fallback_used, proposals

    def _apply_agent_updates_after_round(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
        problem: str,
        round_discussion: list[dict[str, str]],
        round_id: int,
        image_path: str = "",
    ) -> list[dict[str, Any]]:
        """Run optional per-agent updates concurrently after a debate round."""
        proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
        update_outputs = self._parallel_agent_calls(
            self._agent_update_after_round,
            history=history,
            per_agent_kwargs=[
                {
                    "sample_id": sample_id,
                    "problem": problem,
                    "current_proposal": proposal_by_agent.get(agent.name),
                    "round_discussion": round_discussion,
                    "round_id": round_id,
                    "image_path": image_path,
                }
                for agent in self.agents
            ],
        )
        updated: list[dict[str, Any]] = []
        for index, agent in enumerate(self.agents):
            response = update_outputs[index]["response"]
            if response is not None:
                updated.append(response)
                continue
            fallback = proposal_by_agent.get(agent.name)
            if fallback is not None:
                updated.append(fallback)
        return updated

    def _agent_propose(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
    ) -> dict[str, Any] | None:
        agent_system, agent_user_template, _, _ = _prompts_for_sample(sample_id)
        user_prompt = agent_user_template.format(
            history_text=history.format_history_text(),
            agent_name=agent.name,
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_system.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_proposal(raw, agent_name=agent.name)
            return self._apply_agent_action_rules(parsed)
        except ParseError:
            return None

    @staticmethod
    def _enforce_utterance_rules(
        utterance: dict[str, Any],
        *,
        debate_type: str,
    ) -> dict[str, Any]:
        top5 = merge_aliases_within_distribution(utterance.get("top5_candidates", []))
        top1_prob = top5[0]["probability"] if top5 else 0.0
        utterance["top5_candidates"] = top5

        if _guess_only_mode():
            if utterance["utterance_type"] == "POSITION":
                utterance["position"] = "GUESS"
            if utterance["utterance_type"] == "VOTE" and not utterance.get("abstain"):
                vote = utterance.get("vote") or {}
                utterance["vote"] = {
                    "type": "GUESS",
                    "content": str(vote.get("content", "")).strip(),
                }
            if utterance["utterance_type"] == "RESPONSE":
                revised = utterance.get("revised_proposal")
                if isinstance(revised, dict):
                    revised["type"] = "GUESS"
            return utterance

        if debate_type == DEBATE_TYPE_QUESTION:
            if utterance["utterance_type"] == "POSITION" and utterance.get("position") == "GUESS":
                utterance["position"] = "QUESTION"
                utterance["content"] = (
                    f"Is the hidden entity {top5[0]['name']}?"
                    if top5
                    else "Is it alive?"
                )
            if utterance["utterance_type"] == "VOTE" and not utterance.get("abstain"):
                vote = utterance.get("vote") or {}
                if vote.get("type") == "GUESS":
                    utterance["vote"] = {
                        "type": "QUESTION",
                        "content": (
                            vote.get("content")
                            if "?" in str(vote.get("content", ""))
                            else f"Is the hidden entity {top5[0]['name']}?"
                        ),
                    }

        if utterance["utterance_type"] == "VOTE" and not utterance.get("abstain"):
            vote = utterance.get("vote") or {}
            if vote.get("type") == "GUESS" and top1_prob < config.GUESS_CONFIDENCE_THRESHOLD:
                utterance["vote"] = {
                    "type": "QUESTION",
                    "content": f"Is the hidden entity {top5[0]['name']}?",
                }

        return utterance

    def _run_debate_phase(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        problem: str,
        proposals: list[dict[str, Any]],
        transcript: DebateTranscript,
        debate_type: str,
        phase: str,
        round_id: int,
        image_path: str = "",
    ) -> dict[str, Any] | None:
        (
            debate_system_template,
            position_user,
            response_user,
            vote_user,
            debate_type_constraint,
        ) = _real_debate_prompts_for_sample(sample_id)
        debate_system = debate_system_template.format(agent_name=agent.name)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        common = {
            "agent_proposals": _format_agent_proposals(proposals),
            "transcript_text": transcript.format_for_prompt(),
            "debate_type": debate_type,
            "debate_type_constraint": (
                debate_type_constraint
                if _guess_only_mode()
                else _debate_type_constraint(debate_type)
            ),
            "agent_name": agent.name,
            "round_id": round_id,
            "max_debate_rounds": config.MAX_DEBATE_ROUNDS,
            **context,
        }

        if phase == "POSITION":
            user_prompt = position_user.format(**common)
            parser = parse_position
        elif phase == "RESPONSE":
            user_prompt = response_user.format(**common)
            parser = parse_response
        elif phase == "VOTE":
            user_prompt = vote_user.format(**common)
            parser = parse_vote
        else:
            raise ValueError(f"Unknown debate phase: {phase}")

        raw = agent.llm_client.chat(
            system_prompt=debate_system.strip(),
            user_prompt=user_prompt.strip(),
            image_path=image_path or None,
        )
        try:
            utterance = parser(raw, agent_name=agent.name)
            return self._enforce_utterance_rules(utterance, debate_type=debate_type)
        except ParseError:
            return None

    def _run_real_debate_round(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        debate_type: str,
        sample_id: str,
        problem: str,
        round_id: int,
        image_path: str = "",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], DebateTranscript]:
        transcript = DebateTranscript()
        phase_logs: list[dict[str, Any]] = []
        votes: list[dict[str, Any]] = []

        for phase in config.DEBATE_PHASES:
            outputs = self._parallel_agent_calls(
                self._run_debate_phase,
                history=history,
                shared_kwargs={
                    "sample_id": sample_id,
                    "problem": problem,
                    "proposals": proposals,
                    "transcript": transcript,
                    "debate_type": debate_type,
                    "phase": phase,
                    "round_id": round_id,
                    "image_path": image_path,
                },
            )

            for output in outputs:
                agent_name = output["agent_name"]
                utterance = output["response"]
                phase_logs.append(
                    {
                        "phase": phase,
                        "agent": agent_name,
                        "utterance": utterance,
                    }
                )
                if utterance is not None:
                    transcript.add(utterance)
                    if phase == "VOTE":
                        votes.append(utterance)

        return phase_logs, votes, transcript

    def _run_real_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        debate_type: str,
        sample_id: str,
        problem: str = "",
        image_path: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any], bool, list[dict[str, Any]]]:
        debate_logs: list[dict[str, Any]] = []
        initial_shared_answer = _shared_answer_from_candidates(
            _initial_debate_state(proposals)["candidate_distribution"]
        )
        votes: list[dict[str, Any]] = []
        transcript = DebateTranscript()

        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            before_agent_answers = _agent_answers_from_proposals(proposals)
            before_shared_answer = _shared_answer_from_candidates(
                _initial_debate_state(proposals)["candidate_distribution"]
            )

            phase_logs, votes, transcript = self._run_real_debate_round(
                history=history,
                proposals=proposals,
                debate_type=debate_type,
                sample_id=sample_id,
                problem=problem,
                round_id=round_id,
                image_path=image_path,
            )

            proposals = _apply_debate_revisions(proposals, transcript.to_list())
            after_agent_answers = _agent_answers_from_proposals(proposals)
            after_shared_answer = _shared_answer_from_candidates(
                _initial_debate_state(proposals)["candidate_distribution"]
            )

            if round_id == 1:
                round_entry_reference = initial_shared_answer
            else:
                round_entry_reference = debate_logs[-1]["after"]["shared_answer"]

            consensus = detect_consensus(votes)
            discussion = _discussion_from_phase_logs(phase_logs)

            debate_logs.append(
                {
                    "round": round_id,
                    "before": {
                        "agent_answers": before_agent_answers,
                        "shared_answer": before_shared_answer,
                    },
                    "round_entry_shared_answer_change": _answer_change(
                        round_entry_reference,
                        before_shared_answer,
                    ),
                    "phases": phase_logs,
                    "discussion": discussion,
                    "transcript": transcript.to_list(),
                    "votes": votes,
                    "after": {
                        "agent_answers": after_agent_answers,
                        "shared_answer": after_shared_answer,
                        "agent_answer_changes": _agent_answer_changes(
                            before_agent_answers,
                            after_agent_answers,
                        ),
                        "shared_answer_change": _answer_change(
                            before_shared_answer,
                            after_shared_answer,
                        ),
                    },
                    "consensus": consensus is not None,
                    "consensus_rule": (
                        consensus.get("consensus_rule") if consensus is not None else None
                    ),
                    "provisional_answer": (
                        after_shared_answer["answer"]
                        if after_shared_answer is not None
                        else None
                    ),
                }
            )

            if consensus is not None:
                final_action = {
                    "type": consensus["type"],
                    "content": consensus["content"],
                }
                return debate_logs, final_action, False, proposals

        fallback = apply_fallback(
            debate_type=debate_type,
            proposals=proposals,
            transcript_entries=transcript.to_list(),
            votes=votes,
            history_has_asked=history.has_asked,
        )
        final_action = {
            "type": fallback["type"],
            "content": fallback["content"],
        }
        return debate_logs, final_action, True, proposals

    @staticmethod
    def _debate_type_constraint(debate_type: str) -> str:
        if debate_type == DEBATE_TYPE_QUESTION:
            return (
                "QUESTION_DEBATE: No agent proposed GUESS. "
                "Your position and vote must be QUESTION only."
            )
        return (
            "GUESS_DEBATE: At least one agent proposed GUESS. "
            "You may vote GUESS or QUESTION based on your belief."
        )

    @staticmethod
    def _fallback_discussion(proposals: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Derive short statements from agent proposals when debate omits discussion."""
        discussion: list[dict[str, str]] = []
        proposal_by_agent = {proposal["agent"]: proposal for proposal in proposals}
        for agent_name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]:
            proposal = proposal_by_agent.get(agent_name)
            if proposal is None:
                discussion.append(
                    {
                        "agent": agent_name,
                        "position": "QUESTION",
                        "content": truncate_words("No valid proposal from me this round."),
                    }
                )
                continue

            position = proposal["proposal"]["type"]
            if position == "GUESS" or _guess_only_mode():
                content = (
                    f"My answer is {proposal['proposal']['content']}; "
                    "I stand by this answer."
                )
            else:
                content = (
                    f"I want to ask: {proposal['proposal']['content']} "
                    "to narrow candidates further."
                )
            discussion.append(
                {
                    "agent": agent_name,
                    "position": position,
                    "content": truncate_words(content),
                }
            )
        return discussion

    @staticmethod
    def _pick_question(
        *,
        history: GameHistory,
        question_ranking: list[dict[str, Any]],
        proposals: list[dict[str, Any]],
        candidate_distribution: list[dict[str, Any]],
    ) -> str:
        for item in question_ranking:
            question = str(item["question"]).strip()
            if question and not history.has_asked(question):
                return question

        for proposal in proposals:
            if proposal["proposal"]["type"] != "QUESTION":
                continue
            question = proposal["proposal"]["content"].strip()
            if question and not history.has_asked(question):
                return question

        if question_ranking:
            return str(question_ranking[0]["question"]).strip()

        if candidate_distribution:
            return f"Is the hidden entity {candidate_distribution[0]['name']}?"

        return "Is it a living thing?"

    def _resolve_current_action(
        self,
        debate_state: dict[str, Any],
        *,
        debate_type: str,
        history: GameHistory,
        proposals: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Resolve current_action for a debate round, enforcing debate_type constraints."""
        candidate_distribution = merge_aliases_within_distribution(
            debate_state["candidate_distribution"]
        )

        if _guess_only_mode():
            if candidate_distribution:
                return {
                    "type": "GUESS",
                    "content": str(candidate_distribution[0]["name"]).strip(),
                }
            for proposal in proposals:
                if proposal["proposal"]["type"] == "GUESS":
                    return {
                        "type": "GUESS",
                        "content": str(proposal["proposal"]["content"]).strip(),
                    }
            raise RuntimeError("No GUESS available in guess-only debate")

        proposed_action = {
            "type": debate_state["final_action"]["type"].strip().upper(),
            "content": debate_state["final_action"]["content"].strip(),
        }
        candidate_distribution = merge_aliases_within_distribution(
            debate_state["candidate_distribution"]
        )
        question_ranking = _sorted_questions(debate_state["question_ranking"])

        if debate_type == DEBATE_TYPE_QUESTION:
            question = self._pick_question(
                history=history,
                question_ranking=question_ranking,
                proposals=proposals,
                candidate_distribution=candidate_distribution,
            )
            return {"type": "QUESTION", "content": question}

        if proposed_action["type"] == "GUESS":
            if candidate_distribution:
                top_candidate = candidate_distribution[0]
                return {
                    "type": "GUESS",
                    "content": str(top_candidate["name"]).strip(),
                }
            question = self._pick_question(
                history=history,
                question_ranking=question_ranking,
                proposals=proposals,
                candidate_distribution=candidate_distribution,
            )
            return {"type": "QUESTION", "content": question}

        question = self._pick_question(
            history=history,
            question_ranking=question_ranking,
            proposals=proposals,
            candidate_distribution=candidate_distribution,
        )
        return {"type": "QUESTION", "content": question}

    def _apply_fallback(
        self,
        debate_state: dict[str, Any],
        *,
        debate_type: str,
        history: GameHistory,
        proposals: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply fallback after max debate rounds without consensus."""
        candidate_distribution = merge_aliases_within_distribution(
            debate_state["candidate_distribution"]
        )

        if _guess_only_mode():
            return _team_final_from_proposals(proposals)

        action_distribution = debate_state["action_distribution"]
        candidate_distribution = merge_aliases_within_distribution(
            debate_state["candidate_distribution"]
        )
        question_ranking = _sorted_questions(debate_state["question_ranking"])

        if debate_type == DEBATE_TYPE_QUESTION:
            question = self._pick_question(
                history=history,
                question_ranking=question_ranking,
                proposals=proposals,
                candidate_distribution=candidate_distribution,
            )
            return {"type": "QUESTION", "content": question}

        guess_prob = float(action_distribution.get("GUESS", 0))
        question_prob = float(action_distribution.get("QUESTION", 0))

        if guess_prob >= question_prob:
            if candidate_distribution:
                return {
                    "type": "GUESS",
                    "content": str(candidate_distribution[0]["name"]).strip(),
                }
            question = self._pick_question(
                history=history,
                question_ranking=question_ranking,
                proposals=proposals,
                candidate_distribution=candidate_distribution,
            )
            return {"type": "QUESTION", "content": question}

        question = self._pick_question(
            history=history,
            question_ranking=question_ranking,
            proposals=proposals,
            candidate_distribution=candidate_distribution,
        )
        return {"type": "QUESTION", "content": question}

    def _run_coordinator_guess_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        debate_type: str,
        sample_id: str,
        problem: str = "",
        image_path: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any], bool, list[dict[str, Any]]]:
        """Legacy geometry debate: coordinator LLM + per-agent updates."""
        shared_state = _initial_debate_state(proposals)
        debate_logs: list[dict[str, Any]] = []
        initial_shared_answer = _shared_answer_from_candidates(
            shared_state["candidate_distribution"]
        )

        _, _, debate_system, debate_user_template = _prompts_for_sample(sample_id)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            before_agent_answers = _agent_answers_from_proposals(proposals)
            before_shared_answer = _shared_answer_from_candidates(
                shared_state["candidate_distribution"]
            )

            if round_id == config.MAX_DEBATE_ROUNDS:
                final_round_instruction = (
                    "IMPORTANT — FINAL DEBATE ROUND: This is the last allowed round "
                    f"({round_id}/{config.MAX_DEBATE_ROUNDS}). "
                    "If you are not yet confident, debate further; otherwise you must "
                    "converge on ONE final team answer now. "
                    "Set consensus to true, final_action.type to GUESS, "
                    "and put the agreed final answer in final_action.content."
                )
            else:
                final_round_instruction = (
                    "If the team is already confident enough, you may set consensus to true "
                    "and output the final GUESS now. Otherwise keep debating (up to "
                    f"{config.MAX_DEBATE_ROUNDS} rounds total)."
                )

            user_prompt = debate_user_template.format(
                agent_proposals=_format_agent_proposals(proposals),
                shared_debate_state=json.dumps(shared_state, ensure_ascii=False, indent=2),
                debate_type=debate_type,
                round_id=round_id,
                max_debate_rounds=config.MAX_DEBATE_ROUNDS,
                final_round_instruction=final_round_instruction,
                **context,
            )

            raw = self.debate_llm_client.chat(
                system_prompt=debate_system.strip(),
                user_prompt=user_prompt.strip(),
                image_path=image_path or None,
            )
            parsed = parse_debate_state(raw)
            discussion = parsed["discussion"] or self._fallback_discussion(proposals)

            if round_id == 1:
                round_entry_reference = initial_shared_answer
            else:
                round_entry_reference = debate_logs[-1]["after"]["shared_answer"]
            round_entry_shared_answer_change = _answer_change(
                round_entry_reference,
                before_shared_answer,
            )

            proposals = self._apply_agent_updates_after_round(
                history=history,
                proposals=proposals,
                sample_id=sample_id,
                problem=problem,
                round_discussion=discussion,
                round_id=round_id,
                image_path=image_path,
            )
            shared_state = _shared_state_from_proposals(proposals)
            after_agent_answers = _agent_answers_from_proposals(proposals)
            after_shared_answer = _shared_answer_from_candidates(
                shared_state["candidate_distribution"]
            )
            agent_answer_changes = _agent_answer_changes(
                before_agent_answers,
                after_agent_answers,
            )
            shared_answer_change = _answer_change(
                before_shared_answer,
                after_shared_answer,
            )
            team_consensus = _has_team_consensus(proposals)
            debate_logs.append(
                {
                    "round": round_id,
                    "before": {
                        "agent_answers": before_agent_answers,
                        "shared_answer": before_shared_answer,
                    },
                    "round_entry_shared_answer_change": round_entry_shared_answer_change,
                    "discussion": discussion,
                    "after": {
                        "agent_answers": after_agent_answers,
                        "shared_answer": after_shared_answer,
                        "agent_answer_changes": agent_answer_changes,
                        "shared_answer_change": shared_answer_change,
                    },
                    "consensus": team_consensus,
                    "provisional_answer": (
                        after_shared_answer["answer"]
                        if after_shared_answer is not None
                        else None
                    ),
                }
            )

            if team_consensus:
                final_action = _team_final_from_proposals(proposals)
                return debate_logs, final_action, False, proposals

            if round_id == config.MAX_DEBATE_ROUNDS:
                final_action = _team_final_from_proposals(proposals)
                return debate_logs, final_action, True, proposals

        raise RuntimeError("Coordinator guess debate ended without a final action")

    def _run_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        debate_type: str,
        sample_id: str,
        problem: str = "",
        image_path: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any], bool, list[dict[str, Any]]]:
        if not proposals:
            raise RuntimeError("No valid agent proposals to debate")

        if _use_real_debate():
            return self._run_real_debate(
                history=history,
                proposals=proposals,
                debate_type=debate_type,
                sample_id=sample_id,
                problem=problem,
                image_path=image_path,
            )

        if _use_coordinator_guess_debate():
            return self._run_coordinator_guess_debate(
                history=history,
                proposals=proposals,
                debate_type=debate_type,
                sample_id=sample_id,
                problem=problem,
                image_path=image_path,
            )

        if _use_structured_debate():
            return self._run_structured_debate(
                history=history,
                proposals=proposals,
                debate_type=debate_type,
                sample_id=sample_id,
                problem=problem,
                image_path=image_path,
            )

        shared_state = _initial_debate_state(proposals)
        debate_logs: list[dict[str, Any]] = []
        latest_parsed: dict[str, Any] | None = None
        initial_shared_answer = _shared_answer_from_candidates(
            shared_state["candidate_distribution"]
        )

        _, _, debate_system, debate_user_template = _prompts_for_sample(sample_id)
        context = _agent_context_kwargs(
            sample_id=sample_id,
            problem=problem,
            history=history,
        )
        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            before_agent_answers = _agent_answers_from_proposals(proposals)
            before_shared_answer = _shared_answer_from_candidates(
                shared_state["candidate_distribution"]
            )

            if round_id == config.MAX_DEBATE_ROUNDS:
                final_round_instruction = (
                    "IMPORTANT — FINAL DEBATE ROUND: This is the last allowed round "
                    f"({round_id}/{config.MAX_DEBATE_ROUNDS}). "
                    "If you are not yet confident, debate further; otherwise you must "
                    "converge on ONE final team answer now. "
                    "Set consensus to true, final_action.type to GUESS, "
                    "and put the agreed final answer in final_action.content."
                )
            else:
                final_round_instruction = (
                    "If the team is already confident enough, you may set consensus to true "
                    "and output the final GUESS now. Otherwise keep debating (up to "
                    f"{config.MAX_DEBATE_ROUNDS} rounds total)."
                )

            user_prompt = debate_user_template.format(
                agent_proposals=_format_agent_proposals(proposals),
                shared_debate_state=json.dumps(shared_state, ensure_ascii=False, indent=2),
                debate_type=debate_type,
                round_id=round_id,
                max_debate_rounds=config.MAX_DEBATE_ROUNDS,
                final_round_instruction=final_round_instruction,
                **context,
            )

            raw = self.debate_llm_client.chat(
                system_prompt=debate_system.strip(),
                user_prompt=user_prompt.strip(),
                image_path=image_path or None,
            )
            parsed = parse_debate_state(raw)
            discussion = parsed["discussion"] or self._fallback_discussion(proposals)
            merged_candidates = merge_aliases_within_distribution(
                parsed["candidate_distribution"]
            )
            current_action = self._resolve_current_action(
                parsed,
                debate_type=debate_type,
                history=history,
                proposals=proposals,
            )

            if round_id == 1:
                round_entry_reference = initial_shared_answer
            else:
                round_entry_reference = debate_logs[-1]["after"]["shared_answer"]
            round_entry_shared_answer_change = _answer_change(
                round_entry_reference,
                before_shared_answer,
            )

            after_shared_answer = _shared_answer_from_candidates(merged_candidates)
            shared_answer_change = _answer_change(before_shared_answer, after_shared_answer)
            after_agent_answers = list(before_agent_answers)
            agent_answer_changes = _agent_answer_changes(
                before_agent_answers,
                after_agent_answers,
            )

            state_update: dict[str, Any] = {
                "action_distribution": parsed["action_distribution"],
                "candidate_distribution": merged_candidates,
                "question_ranking": parsed["question_ranking"],
                "consensus": parsed["consensus"],
                "current_action": current_action,
            }
            debate_logs.append(
                {
                    "round": round_id,
                    "discussion": discussion,
                    "state_update": state_update,
                }
            )

            latest_parsed = parsed
            shared_state = {
                "action_distribution": parsed["action_distribution"],
                "candidate_distribution": merged_candidates,
                "question_ranking": parsed["question_ranking"],
                "consensus": parsed["consensus"],
            }

            if parsed["consensus"]:
                return debate_logs, current_action, False, proposals

        assert latest_parsed is not None
        final_action = self._apply_fallback(
            latest_parsed,
            debate_type=debate_type,
            history=history,
            proposals=proposals,
        )

        return debate_logs, final_action, True, proposals

    def _play_solve_once(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        problem: str = "",
        image_path: str = "",
    ) -> dict[str, Any]:
        history = GameHistory()
        solve_outputs = self._parallel_agent_calls(
            self._agent_solve,
            history=history,
            shared_kwargs={
                "sample_id": sample_id,
                "problem": problem,
                "image_path": image_path,
            },
        )
        raw_initial = _responses_from_agent_outputs(solve_outputs)
        initial_proposals = [
            proposal for proposal in raw_initial if proposal is not None
        ]
        debate_type = _determine_debate_type(initial_proposals)
        debate_logs, final_action, fallback_used, final_proposals = self._run_debate(
            history=history,
            proposals=copy.deepcopy(initial_proposals),
            debate_type=debate_type,
            sample_id=sample_id,
            problem=problem,
            image_path=image_path,
        )
        final_shared_answer = _shared_answer_from_candidates(
            aggregate_agent_top5_lists(
                [proposal["top5_candidates"] for proposal in final_proposals]
            )
        )
        incomplete = bool(final_action.get("incomplete"))
        model_answer = None if incomplete else (
            str(final_action.get("content", "")).strip() or None
        )
        model_probability = (
            None
            if incomplete
            else (
                float(final_shared_answer["probability"])
                if final_shared_answer is not None
                else None
            )
        )
        solve_log = _build_guess_only_solve_log(
            initial_proposals=initial_proposals,
            final_proposals=final_proposals,
            debate_logs=debate_logs,
            final_action=final_action,
            fallback_used=fallback_used,
        )
        if incomplete:
            solve_log["incomplete"] = True
            solve_log["incomplete_reason"] = final_action.get(
                "consensus_rule", "unresolved_split"
            )

        return _build_solve_result(
            sample_id=sample_id,
            method=config.METHOD_MAS_DEBATE,
            problem=problem,
            image_path=image_path,
            ground_truth=hidden_entity,
            model_answer=model_answer,
            model_probability=model_probability,
            solve_log=solve_log,
            error=(
                {
                    "type": "debate_incomplete",
                    "message": "Debate ended without a resolved team answer.",
                }
                if incomplete
                else None
            ),
        )

    def play(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        problem: str = "",
        image_path: str = "",
    ) -> dict[str, Any]:
        """Run one sample and return a one-shot solve result."""
        return self._play_solve_once(
            sample_id=sample_id,
            hidden_entity=hidden_entity,
            problem=problem,
            image_path=image_path,
        )
