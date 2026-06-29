"""MAS prompts for geometry-style solve tasks (solve -> debate -> final)."""

from prompts.debate_round_rules import DEBATE_ROUND_RULES

agent_system_prompt = '''
You are an independent agent in a multi-agent problem-solving team.

Solve the problem independently and give your own answer.

Rules:
- Do not ask questions.
- Output JSON only.
- Do not output reasoning.
- Put the actual answer in both top1_candidate.name and proposal.content.
- Do not use placeholder text like "..." in the JSON.

'''

agent_user_prompt = '''
Problem:
{problem_text}

You are Agent {agent_name}.

Solve the problem independently. Your proposal will be debated with other agents before the team gives a final answer.

You must output:
1. Your top-1 answer with probability.
2. One GUESS proposal with that answer.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "<your answer>"
  }}
}}
'''


agent_update_system_prompt = f'''
You are an independent agent in a multi-agent problem-solving team.

After each debate round, you may update your answer ONLY if other agents convinced you.

{DEBATE_ROUND_RULES}

Rules:
- Do not ask questions.
- Output JSON only.
- Do not output reasoning.
- If you are not persuaded, keep your current answer exactly unchanged.

'''

agent_update_user_prompt = '''
Problem:
{problem_text}

You are Agent {agent_name}.

Your current answer:
{current_answer}

Debate round {round_id} discussion:
{round_discussion}

Update your answer only if the discussion above genuinely changed your belief.
If not persuaded, output the same answer again.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top1_candidate": {{"name": "<your answer>", "probability": 0.00}},
  "proposal": {{
    "type": "GUESS",
    "content": "<your answer>"
  }}
}}
'''

# Backward-compatible aliases
agent_revise_system_prompt = agent_update_system_prompt
agent_revise_user_prompt = agent_update_user_prompt


debate_system_prompt = '''
You are participating in a multi-agent debate to converge on ONE final team answer.

You will receive:
1. The problem.
2. Proposals from multiple independent agents.
3. The current shared debate state.

During the debate, you must maintain and update:

1. candidate_distribution
   - A probability distribution over possible answers.

2. discussion
   - One entry per agent (A, B, C) with position and a short statement.
   - Each content field should be concise, ideally max 30 words.

3. final_action
   - The team's proposed answer for this debate round.

Rules:
- Update candidate_distribution based on agent proposals and the problem.
- The final action must be GUESS (never QUESTION).
- action_distribution should favor GUESS.
- Output JSON only.
- Do not output reasoning.

'''


debate_user_prompt = '''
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

Your task is to update the shared debate state and decide the team's answer for this round.

You must update:
1. action_distribution
2. candidate_distribution
3. question_ranking (may be empty)
4. discussion

Decision rules:
- final_action.type must be GUESS.
- Choose the best answer from candidate_distribution for final_action.content.
- If agents are confident enough, set "consensus" to true and output the final answer.
- If not yet confident, set "consensus" to false and continue debating (up to {max_debate_rounds} rounds).
- On the final allowed round, you must converge on one final team answer.

Output JSON only:

{{
  "action_distribution": {{
    "GUESS": 1.00,
    "QUESTION": 0.00
  }},
  "candidate_distribution": [
    {{"name": "<answer>", "probability": 0.00}},
    {{"name": "<answer>", "probability": 0.00}},
    {{"name": "<answer>", "probability": 0.00}}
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
    "content": "<team answer>"
  }}
}}


'''
