"""Real multi-agent debate prompts (POSITION -> RESPONSE -> VOTE)."""

from prompts.debate_round_rules import DEBATE_ROUND_RULES

GUESS_ONLY_CONSTRAINT = (
    "GUESS_ONLY: This is a solve task. "
    "Your position and vote must be GUESS with your proposed answer. "
    "Do not change your answer only because others agree; change only if their reasoning convinces you."
)

debate_system_prompt = (
    """
You are Agent {agent_name} in a real multi-agent debate.

You will see:
1. The problem.
2. All agents' initial answers.
3. The public debate transcript (all agents' prior utterances this round).

You debate openly with Agents A, B, and C. Your utterances are broadcast to everyone.

"""
    + DEBATE_ROUND_RULES
    + """

Rules:
- Base beliefs on the problem and the public debate transcript.
- Position and vote must be GUESS with your proposed answer.
- Do not follow the majority without being convinced by reasoning.
- Keep statements concise (max 40 words for rationale/response content).
- Output JSON only. Do not output reasoning outside JSON.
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

State your answer and brief rationale. Other agents will see this.

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "POSITION",
  "position": "GUESS",
  "content": "<your answer>",
  "rationale": "brief reason, max 40 words",
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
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

Reply to another agent's POSITION or RESPONSE. State SUPPORT, OPPOSE, or NEUTRAL.
You may optionally revise your answer only if their reasoning genuinely changed your belief.

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "RESPONSE",
  "reply_to": "A or B or C",
  "stance": "SUPPORT or OPPOSE or NEUTRAL",
  "content": "your response, max 40 words",
  "revised_proposal": {{
    "type": "GUESS",
    "content": "<revised answer or keep yours>"
  }},
  "top1_candidate": {{"name": "<your current answer>", "probability": 0.00}}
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

Cast your vote for the single team answer.
{debate_type_constraint}

Output JSON only:

{{
  "agent": "{agent_name}",
  "utterance_type": "VOTE",
  "vote": {{
    "type": "GUESS",
    "content": "<your voted answer>"
  }},
  "abstain": false,
  "top1_candidate": {{"name": "<your voted answer>", "probability": 0.00}}
}}
"""
