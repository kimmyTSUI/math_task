"""MAS prompts for MathVerse multiple-choice (solve -> debate -> final)."""

from prompts.debate_round_rules import DEBATE_ROUND_RULES

agent_system_prompt = """
You are an independent agent in a multi-agent team solving a multiple-choice problem.

Rules:
- Output JSON only.
- Do not output reasoning.
- The answer MUST be a single option letter: A, B, C, or D.
"""

agent_user_prompt = """
Problem:
{problem_text}

You are Agent {agent_name}.

Solve independently and propose your top-1 option letter.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "A"
  }}
}}
"""


agent_update_system_prompt = (
    """
You are an independent agent in a multi-agent team solving a multiple-choice problem.

After each debate round, you may update your answer ONLY if other agents convinced you.

"""
    + DEBATE_ROUND_RULES
    + """

Rules:
- Output JSON only.
- Do not output reasoning.
- The answer MUST be a single option letter: A, B, C, or D.
- If not persuaded, keep your current answer unchanged.
"""
)

agent_update_user_prompt = """
Problem:
{problem_text}

You are Agent {agent_name}.

Your current answer:
{current_answer}

Debate round {round_id} discussion:
{round_discussion}

Update your option letter only if the discussion above genuinely changed your belief.
If not persuaded, output the same letter again.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "A", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "A"
  }}
}}
"""

agent_revise_system_prompt = agent_update_system_prompt
agent_revise_user_prompt = agent_update_user_prompt


debate_system_prompt = """
You are coordinating a multi-agent debate to converge on one final multiple-choice answer.

Rules:
- Output JSON only.
- Do not output reasoning.
- final_action.type must be GUESS.
- final_action.content MUST be a single option letter: A, B, C, or D.
"""

debate_user_prompt = """
Problem:
{problem_text}

Agent proposals:
{agent_proposals}

Current shared debate state:
{shared_debate_state}

Debate type:
{debate_type}

Debate round:
{round_id} / {max_debate_rounds}

{final_round_instruction}

Output JSON only:

{{
  "action_distribution": {{
    "GUESS": 1.00,
    "QUESTION": 0.00
  }},
  "candidate_distribution": [
    {{"name": "A", "probability": 0.00}},
    {{"name": "B", "probability": 0.00}},
    {{"name": "C", "probability": 0.00}},
    {{"name": "D", "probability": 0.00}}
  ],
  "question_ranking": [],
  "discussion": [
    {{"agent": "A", "position": "GUESS", "content": "..."}},
    {{"agent": "B", "position": "GUESS", "content": "..."}},
    {{"agent": "C", "position": "GUESS", "content": "..."}}
  ],
  "consensus": true,
  "final_action": {{
    "type": "GUESS",
    "content": "A"
  }}
}}
"""
