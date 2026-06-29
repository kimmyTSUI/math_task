"""Structured MAS debate prompts (coordinator-mediated challenge / full discussion)."""

ANSWER_FORMAT_HINT = (
    "Give the actual answer to the problem (number, expression, or short text)."
)

challenge_system_prompt = """
You are an independent agent in a multi-agent problem-solving team.

The majority of agents chose a different answer than you.
Explain your dissent clearly and factually. Do not change your answer in this step.

Rules:
- Output JSON only.
- Do not output reasoning outside JSON.
- Be concise; each field max 50 words.
"""

challenge_user_prompt = """
Problem:
{problem_text}

Current answers:
{agent_proposals}

Majority answer: {majority_answer}
Majority agents: {majority_agents}
Your answer: {your_answer}

Explain:
1. Why you disagree with the majority answer.
2. Where the majority answer may be wrong.
3. The key basis for your own answer.

Output JSON only:

{{
  "agent": "{agent_name}",
  "answer": "{your_answer}",
  "disagreement_reason": "...",
  "majority_weakness": "...",
  "key_basis": "..."
}}
"""

full_discussion_system_prompt = """
You are an independent agent in a multi-agent problem-solving team.

All three agents gave different answers. Explain your position clearly and factually.
Do not change your answer in this step.

Rules:
- Output JSON only.
- Do not output reasoning outside JSON.
- Be concise; each field max 50 words.
"""

full_discussion_user_prompt = """
Problem:
{problem_text}

Current answers:
{agent_proposals}

Your answer: {your_answer}

Explain:
1. Why you chose this answer.
2. Where the other answers may be wrong.
3. The key basis for your answer.

Output JSON only:

{{
  "agent": "{agent_name}",
  "answer": "{your_answer}",
  "why_this_answer": "...",
  "others_weakness": "...",
  "key_basis": "..."
}}
"""

silent_update_system_prompt = """
You are an independent agent in a multi-agent problem-solving team.

After a debate round, update your answer if others convinced you.
Output only your final answer — no explanation.

Rules:
- Do not ask questions.
- Output JSON only.
- Do not output reasoning.
- If not persuaded, keep your current answer exactly unchanged.
"""

silent_update_user_prompt = """
Problem:
{problem_text}

Your current answer:
{current_answer}

Coordinator broadcast (information only — coordinator does not judge correctness):
{coordinator_broadcast}

Update your answer only if the broadcast genuinely changed your belief.
If not persuaded, output the same answer again. Do not explain why.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "<your answer>"
  }}
}}
"""

final_vote_system_prompt = """
You are an independent agent in a multi-agent problem-solving team.

Debate rounds ended without full agreement. Cast your final vote for the best answer.

Rules:
- Output JSON only.
- Do not output reasoning.
- Vote for one concrete answer to the problem.
"""

final_vote_user_prompt = """
Problem:
{problem_text}

Agent proposals after debate:
{agent_proposals}

Debate summary:
{debate_summary}

Cast your final vote for the single best answer to this problem.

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
