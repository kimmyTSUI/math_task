"""Real multi-agent debate prompts for MathVerse multiple-choice."""

from prompts.debate_round_rules import DEBATE_ROUND_RULES

GUESS_ONLY_CONSTRAINT = (
    "GUESS_ONLY: This is a multiple-choice task. "
    "Your position and vote must be GUESS with a single option letter (A, B, C, or D). "
    "Do not change your answer only because others agree; change only if their reasoning convinces you."
)

debate_system_prompt = (
    """
You are Agent {agent_name} in a real multi-agent debate for a multiple-choice problem.

You will see:
1. The problem.
2. All agents' initial option letters.
3. The public debate transcript (all agents' prior utterances this round).

"""
    + DEBATE_ROUND_RULES
    + """

Rules:
- Position and vote must be GUESS with one option letter: A, B, C, or D.
- Do not follow the majority without being convinced by reasoning.
- Keep statements concise (max 40 words).
- Output JSON only.
"""
)

position_user_prompt = """
Problem:
{problem_text}

Initial agent proposals:
{agent_proposals}

Public debate transcript:
{transcript_text}

Debate round: {round_id} / {max_debate_rounds}
Phase: POSITION (state your public stance)

{debate_type_constraint}

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "POSITION",
  "position": "GUESS",
  "content": "A",
  "rationale": "brief reason, max 40 words",
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "confidence": 0.00
}}
"""

response_user_prompt = (
    """
Problem:
{problem_text}

Initial agent proposals:
{agent_proposals}

Public debate transcript:
{transcript_text}

Debate round: {round_id} / {max_debate_rounds}
Phase: RESPONSE (reply to at least one other agent)

"""
    + DEBATE_ROUND_RULES
    + """

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "RESPONSE",
  "reply_to": "A or B or C",
  "stance": "SUPPORT or OPPOSE or NEUTRAL",
  "content": "your response, max 40 words",
  "revised_proposal": {{
    "type": "GUESS",
    "content": "A"
  }},
  "top1_candidate": {{"name": "A", "probability": 0.00}}
}}
"""
)

vote_user_prompt = """
Problem:
{problem_text}

Initial agent proposals:
{agent_proposals}

Public debate transcript:
{transcript_text}

Debate round: {round_id} / {max_debate_rounds}
Phase: VOTE (final ballot for this debate round)

Cast your vote for one option letter.
{debate_type_constraint}

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "VOTE",
  "vote": {{
    "type": "GUESS",
    "content": "A"
  }},
  "abstain": false,
  "top1_candidate": {{"name": "A", "probability": 0.00}}
}}
"""
