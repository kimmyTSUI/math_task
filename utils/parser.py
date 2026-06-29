"""Parse LLM JSON outputs for agent proposals and debate state."""

from __future__ import annotations

import json
import re
from typing import Any


class ParseError(ValueError):
    """Raised when LLM output cannot be parsed into the expected structure."""


_ACTION_TYPE_ALIASES = {
    "ANSWER": "GUESS",
    "FINAL_ANSWER": "GUESS",
    "FINAL": "GUESS",
    "GUESS_ANSWER": "GUESS",
}

_MC_OPTION_RE = re.compile(r"^([A-F])$", re.IGNORECASE)
_MC_OPTION_IN_TEXT_RE = re.compile(r"\b([A-F])\b")


def _strip_json_control_chars(text: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)


def _truncate_json_string_field(text: str, field: str, *, max_len: int = 240) -> str:
    pattern = rf'("{re.escape(field)}"\s*:\s*")((?:\\.|[^"\\])*)(")'

    def repl(match: re.Match[str]) -> str:
        body = match.group(2)
        if len(body) <= max_len:
            return match.group(0)
        return match.group(1) + body[:max_len] + match.group(3)

    return re.sub(pattern, repl, text, flags=re.DOTALL)


def _json_load_candidates(text: str) -> list[str]:
    candidates = [text]
    stripped = _strip_json_control_chars(text)
    if stripped != text:
        candidates.append(stripped)
    truncated = _truncate_json_string_field(stripped, "reflection")
    if truncated not in candidates:
        candidates.append(truncated)
    compact_reflection = re.sub(
        r'"reflection"\s*:\s*"(?:\\.|[^"\\])*"',
        '"reflection": "revised"',
        truncated,
        count=1,
        flags=re.DOTALL,
    )
    if compact_reflection not in candidates:
        candidates.append(compact_reflection)
    return candidates


def _extract_json_text(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from raw LLM text."""
    if not text or not text.strip():
        raise ParseError("Empty LLM response")

    json_text = _extract_json_text(text)
    last_error: json.JSONDecodeError | None = None
    for candidate in _json_load_candidates(json_text):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(data, dict):
            raise ParseError("Expected a JSON object")
        return data

    if last_error is not None:
        raise ParseError(f"Invalid JSON: {last_error}") from last_error
    raise ParseError("Invalid JSON")


def _normalize_action_type(value: str) -> str:
    action = str(value).strip().upper()
    action = _ACTION_TYPE_ALIASES.get(action, action)
    if action not in {"GUESS", "QUESTION"}:
        raise ParseError(f"Invalid action type: {value}")
    return action


def _coerce_proposal_dict(
    proposal_raw: Any,
    *,
    fallback_content: str = "",
) -> dict[str, Any]:
    if isinstance(proposal_raw, dict):
        return proposal_raw
    if isinstance(proposal_raw, str) and proposal_raw.strip():
        return {"type": "GUESS", "content": proposal_raw.strip()}
    if fallback_content.strip():
        return {"type": "GUESS", "content": fallback_content.strip()}
    raise ParseError("proposal must be an object")


def _maybe_normalize_mc_option(name: str) -> str:
    stripped = name.strip()
    direct = _MC_OPTION_RE.match(stripped)
    if direct:
        return direct.group(1).upper()
    if len(stripped) <= 24:
        match = _MC_OPTION_IN_TEXT_RE.search(stripped.upper())
        if match:
            return match.group(1)
    return stripped


def _normalize_candidates(candidates: Any) -> list[dict[str, Any]]:
    if not isinstance(candidates, list) or not candidates:
        raise ParseError("top5_candidates must be a non-empty list")

    normalized: list[dict[str, Any]] = []
    for item in candidates[:5]:
        if not isinstance(item, dict):
            raise ParseError("Each candidate must be an object")
        name = _resolve_candidate_name(str(item.get("name", "")))
        if not name:
            raise ParseError("Candidate name is required")
        try:
            probability = float(item.get("probability", 0))
        except (TypeError, ValueError) as exc:
            raise ParseError("Candidate probability must be numeric") from exc
        normalized.append({"name": name, "probability": probability})
    return normalized


_PLACEHOLDER_NAMES = {"...", "…", "?"}


def _resolve_candidate_name(name: str, fallback_name: str = "") -> str:
    resolved = str(name).strip()
    if resolved in _PLACEHOLDER_NAMES:
        resolved = ""
    if not resolved:
        resolved = str(fallback_name).strip()
    if resolved in _PLACEHOLDER_NAMES:
        resolved = ""
    if resolved:
        mc = _maybe_normalize_mc_option(resolved)
        if mc != resolved and _MC_OPTION_RE.match(mc):
            return mc
    return resolved


def _normalize_single_candidate(
    candidate: Any,
    *,
    fallback_name: str = "",
) -> dict[str, Any]:
    if isinstance(candidate, str):
        candidate = {"name": candidate, "probability": 1.0}
    if not isinstance(candidate, dict):
        raise ParseError("top1_candidate must be an object")
    name = _resolve_candidate_name(str(candidate.get("name", "")), fallback_name)
    if not name:
        raise ParseError("Candidate name is required")
    try:
        probability = float(candidate.get("probability", 0))
    except (TypeError, ValueError) as exc:
        raise ParseError("Candidate probability must be numeric") from exc
    return {"name": name, "probability": probability}


def parse_agent_proposal(raw_text: str, *, agent_name: str | None = None) -> dict[str, Any]:
    """Parse single-agent or MAS agent proposal JSON."""
    data = extract_json_object(raw_text)
    if agent_name is not None:
        data_agent = str(data.get("agent", agent_name)).strip()
        if data_agent != agent_name:
            data["agent"] = agent_name
        else:
            data["agent"] = data_agent

    proposal_raw = data.get("proposal")
    answer_raw = data.get("answer")
    fallback_content = ""
    if isinstance(answer_raw, str):
        fallback_content = answer_raw.strip()
    proposal_dict = _coerce_proposal_dict(
        proposal_raw,
        fallback_content=fallback_content,
    )

    proposal = {
        "type": _normalize_action_type(proposal_dict.get("type", "GUESS")),
        "content": str(proposal_dict.get("content", "")).strip(),
    }
    if not proposal["content"] and fallback_content:
        proposal["content"] = fallback_content
    if not proposal["content"]:
        raise ParseError("proposal content is required")
    proposal["content"] = _maybe_normalize_mc_option(proposal["content"]) or proposal["content"]

    top1_raw = data.get("top1_candidate")
    if isinstance(top1_raw, str):
        top1_raw = {"name": top1_raw, "probability": 1.0}
    if top1_raw is not None:
        top1 = _normalize_single_candidate(top1_raw, fallback_name=proposal["content"])
        top5 = [top1]
    else:
        top5 = _normalize_candidates(data.get("top5_candidates"))
        if top5 and not top5[0]["name"]:
            top5[0]["name"] = proposal["content"]

    top5_sorted = sorted(top5, key=lambda x: x["probability"], reverse=True)
    result = {
        "top5_candidates": top5,
        "top1": top5_sorted[0],
        "proposal": proposal,
    }
    if agent_name is not None:
        result["agent"] = agent_name
    if "submit" in data:
        result["submit"] = bool(data["submit"])
    reflection = str(data.get("reflection", "")).strip()
    if reflection:
        result["reflection"] = truncate_words(reflection)
    return result


def truncate_words(text: str, max_words: int = 30) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words])


def _normalize_utterance_candidates(data: dict[str, Any], *, fallback_name: str = "") -> list[dict[str, Any]]:
    top1_raw = data.get("top1_candidate")
    if top1_raw is not None:
        top1 = _normalize_single_candidate(top1_raw, fallback_name=fallback_name)
        return [top1]
    return _normalize_candidates(data.get("top5_candidates"))


def parse_position(raw_text: str, *, agent_name: str) -> dict[str, Any]:
    """Parse POSITION utterance from real debate."""
    data = extract_json_object(raw_text)
    utterance_type = str(data.get("utterance_type", "")).strip().upper()
    if utterance_type != "POSITION":
        raise ParseError("utterance_type must be POSITION")

    position = _normalize_action_type(str(data.get("position", "")))
    content = str(data.get("content", "")).strip()
    if not content:
        raise ParseError("POSITION content is required")

    rationale = truncate_words(str(data.get("rationale", "")).strip())
    top5 = _normalize_utterance_candidates(data, fallback_name=content)

    try:
        confidence = float(data.get("confidence", top5[0]["probability"]))
    except (TypeError, ValueError) as exc:
        raise ParseError("confidence must be numeric") from exc

    return {
        "agent": agent_name,
        "utterance_type": "POSITION",
        "position": position,
        "content": content,
        "rationale": rationale,
        "top5_candidates": top5,
        "confidence": confidence,
    }


def parse_response(raw_text: str, *, agent_name: str) -> dict[str, Any]:
    """Parse RESPONSE utterance from real debate."""
    data = extract_json_object(raw_text)
    utterance_type = str(data.get("utterance_type", "")).strip().upper()
    if utterance_type != "RESPONSE":
        raise ParseError("utterance_type must be RESPONSE")

    reply_to = str(data.get("reply_to", "")).strip()
    if not reply_to:
        raise ParseError("reply_to is required for RESPONSE")

    stance = str(data.get("stance", "NEUTRAL")).strip().upper()
    if stance not in {"SUPPORT", "OPPOSE", "NEUTRAL"}:
        raise ParseError(f"Invalid stance: {stance}")

    content = truncate_words(str(data.get("content", "")).strip())
    if not content:
        raise ParseError("RESPONSE content is required")

    top5_raw = data.get("top5_candidates")
    top1_raw = data.get("top1_candidate")
    if top1_raw is not None:
        fallback = ""
        revised_raw = data.get("revised_proposal")
        if isinstance(revised_raw, dict):
            fallback = str(revised_raw.get("content", "")).strip()
        top5 = [_normalize_single_candidate(top1_raw, fallback_name=fallback)]
    elif isinstance(top5_raw, list) and top5_raw:
        top5 = _normalize_candidates(top5_raw)
    else:
        top5 = []

    revised_proposal: dict[str, str] | None = None
    revised_raw = data.get("revised_proposal")
    if revised_raw is not None:
        if not isinstance(revised_raw, dict):
            raise ParseError("revised_proposal must be an object")
        revised_proposal = {
            "type": _normalize_action_type(revised_raw.get("type", "")),
            "content": str(revised_raw.get("content", "")).strip(),
        }
        if not revised_proposal["content"]:
            revised_proposal = None

    result: dict[str, Any] = {
        "agent": agent_name,
        "utterance_type": "RESPONSE",
        "reply_to": reply_to,
        "stance": stance,
        "content": content,
        "top5_candidates": top5,
    }
    if revised_proposal is not None:
        result["revised_proposal"] = revised_proposal
    return result


def parse_vote(raw_text: str, *, agent_name: str) -> dict[str, Any]:
    """Parse VOTE utterance from real debate."""
    data = extract_json_object(raw_text)
    utterance_type = str(data.get("utterance_type", "")).strip().upper()
    if utterance_type != "VOTE":
        raise ParseError("utterance_type must be VOTE")

    abstain = bool(data.get("abstain", False))
    top5 = _normalize_utterance_candidates(data)

    result: dict[str, Any] = {
        "agent": agent_name,
        "utterance_type": "VOTE",
        "abstain": abstain,
        "top5_candidates": top5,
    }

    if abstain:
        return result

    vote_raw = data.get("vote")
    if not isinstance(vote_raw, dict):
        raise ParseError("vote must be an object when not abstaining")

    vote = {
        "type": _normalize_action_type(vote_raw.get("type", "")),
        "content": str(vote_raw.get("content", "")).strip(),
    }
    if not vote["content"]:
        raise ParseError("vote content is required")
    result["vote"] = vote
    return result


def parse_challenge_explanation(raw_text: str, *, agent_name: str) -> dict[str, Any]:
    """Parse minority-agent challenge explanation (2/3 disagreement)."""
    data = extract_json_object(raw_text)
    answer = str(data.get("answer", "")).strip()
    if not answer:
        raise ParseError("challenge explanation requires answer")

    return {
        "agent": agent_name,
        "answer": answer,
        "disagreement_reason": truncate_words(
            str(data.get("disagreement_reason", "")).strip(), max_words=50
        ),
        "majority_weakness": truncate_words(
            str(data.get("majority_weakness", "")).strip(), max_words=50
        ),
        "key_basis": truncate_words(str(data.get("key_basis", "")).strip(), max_words=50),
    }


def parse_full_discussion_explanation(
    raw_text: str,
    *,
    agent_name: str,
) -> dict[str, Any]:
    """Parse one agent's explanation when all three answers differ."""
    data = extract_json_object(raw_text)
    answer = str(data.get("answer", "")).strip()
    if not answer:
        raise ParseError("full discussion explanation requires answer")

    return {
        "agent": agent_name,
        "answer": answer,
        "why_this_answer": truncate_words(
            str(data.get("why_this_answer", "")).strip(), max_words=50
        ),
        "others_weakness": truncate_words(
            str(data.get("others_weakness", "")).strip(), max_words=50
        ),
        "key_basis": truncate_words(str(data.get("key_basis", "")).strip(), max_words=50),
    }


def parse_debate_state(raw_text: str) -> dict[str, Any]:
    """Parse MAS debate shared state and final action."""
    data = extract_json_object(raw_text)

    action_dist = data.get("action_distribution")
    if not isinstance(action_dist, dict):
        raise ParseError("action_distribution must be an object")

    candidate_distribution = _normalize_candidates(data.get("candidate_distribution"))
    question_ranking_raw = data.get("question_ranking")
    if not isinstance(question_ranking_raw, list):
        raise ParseError("question_ranking must be a list")

    question_ranking: list[dict[str, Any]] = []
    for item in question_ranking_raw:
        if not isinstance(item, dict):
            raise ParseError("Each question ranking item must be an object")
        question = str(item.get("question", "")).strip()
        if not question:
            raise ParseError("question ranking requires question text")
        try:
            score = float(item.get("score", 0))
        except (TypeError, ValueError) as exc:
            raise ParseError("question score must be numeric") from exc
        question_ranking.append({"question": question, "score": score})

    final_action_raw = data.get("final_action")
    if not isinstance(final_action_raw, dict):
        raise ParseError("final_action must be an object")

    final_action = {
        "type": _normalize_action_type(final_action_raw.get("type", "")),
        "content": str(final_action_raw.get("content", "")).strip(),
    }
    if not final_action["content"]:
        raise ParseError("final_action content is required")

    discussion_raw = data.get("discussion")
    if discussion_raw is None:
        discussion: list[dict[str, str]] = []
    elif not isinstance(discussion_raw, list):
        raise ParseError("discussion must be a list")
    else:
        discussion = []
        for item in discussion_raw:
            if not isinstance(item, dict):
                raise ParseError("Each discussion item must be an object")
            agent = str(item.get("agent", "")).strip()
            position_raw = str(item.get("position", "")).strip()
            position = _normalize_action_type(position_raw) if position_raw else "QUESTION"
            content = truncate_words(str(item.get("content", "")).strip())
            if not agent or not content:
                raise ParseError("discussion requires agent and content")
            discussion.append({"agent": agent, "position": position, "content": content})

    return {
        "action_distribution": {
            "GUESS": float(action_dist.get("GUESS", 0)),
            "QUESTION": float(action_dist.get("QUESTION", 0)),
        },
        "candidate_distribution": candidate_distribution,
        "question_ranking": question_ranking,
        "discussion": discussion,
        "consensus": bool(data.get("consensus", False)),
        "final_action": final_action,
    }

