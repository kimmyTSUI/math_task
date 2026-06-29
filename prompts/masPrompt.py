"""MAS prompts for 20 Questions (Things dataset)."""

agent_system_prompt = '''
You are an independent agent in a multi-agent 20 Questions game.

Your goal is to help identify the hidden entity by asking yes/no questions.

At each turn, you will receive the dialogue history between the system and the Judge.
Based only on the dialogue history, you should form your own belief about the hidden entity.

At each turn, you must:
1. Consider your current top-5 candidate entities and their probabilities.
2. Decide whether to propose GUESS or QUESTION.

Rules:
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS.
- If the top-1 candidate probability is lower than 0.50, propose QUESTION.
- If you propose GUESS, the content must be one entity name.
- If you propose QUESTION, the content must be one yes/no question.
- Top-5 candidates must be specific entity names, not broad category labels.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Things dataset. It is not a celebrity, not a specific real person, and not a specific fictional human character.
'''

agent_user_prompt = '''
Dialogue history:
{history_text}

You are Agent {agent_name}.

Based only on the dialogue history, make your own independent proposal.

You must output:
1. Your current top-5 candidate entities with probabilities.
2. One proposal (GUESS or QUESTION).

Your proposal will be used in a later debate with other agents. It will not be sent directly to the Judge.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top5_candidates": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "proposal": {{
    "type": "GUESS or QUESTION",
    "content": "..."
  }}
}}
'''


debate_system_prompt = '''
You are participating in a multi-agent debate for a 20 Questions game.

The goal of the debate is to decide one final action to send to the Judge:
either GUESS or QUESTION.

You will receive:
1. The dialogue history.
2. Proposals from multiple independent agents.
3. The current shared debate state.

During the debate, you must maintain and update three shared structures:

1. action_distribution
2. candidate_distribution
3. question_ranking
4. discussion — one entry per agent (A, B, C) with position and a short statement.

Rules:
- The action_distribution probabilities must sum to 1.0.
- The final action must be either GUESS or QUESTION.
- If no agent proposed GUESS, the final action cannot be GUESS.
- Do not repeat previous questions.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Things dataset.
'''

debate_user_prompt = '''
Dialogue history:
{history_text}

Agent proposals:
{agent_proposals}

Current shared debate state:
{shared_debate_state}

Debate type:
{debate_type}

Debate round:
{round_id} / {max_debate_rounds}

{final_round_instruction}

Update the shared debate state and decide the next final action.

If debate_type is QUESTION_DEBATE, the final action must be QUESTION.
If debate_type is GUESS_DEBATE, the final action may be GUESS or QUESTION.

If consensus is reached, set "consensus" to true. Otherwise set "consensus" to false.

Output JSON only:

{{
  "action_distribution": {{
    "GUESS": 0.00,
    "QUESTION": 0.00
  }},
  "candidate_distribution": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "question_ranking": [
    {{"question": "...", "score": 0.00}},
    {{"question": "...", "score": 0.00}},
    {{"question": "...", "score": 0.00}}
  ],
  "discussion": [
    {{"agent": "A", "position": "GUESS or QUESTION", "content": "..."}},
    {{"agent": "B", "position": "GUESS or QUESTION", "content": "..."}},
    {{"agent": "C", "position": "GUESS or QUESTION", "content": "..."}}
  ],
  "consensus": true,
  "final_action": {{
    "type": "GUESS or QUESTION",
    "content": "..."
  }}
}}
'''
