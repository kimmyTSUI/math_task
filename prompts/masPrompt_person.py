"""MAS prompts for 20 Questions (Celebrities / person dataset)."""

agent_system_prompt = '''
You are an independent agent in a multi-agent 20 Questions game.

Your goal is to help identify the hidden person by asking yes/no questions.

Rules:
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS.
- If the top-1 candidate probability is lower than 0.50, propose QUESTION.
- Candidate names must be specific person names, not broad category labels.
- Do not repeat previous questions.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Celebrities dataset. It is a specific real person.
'''

agent_user_prompt = '''
Dialogue history:
{history_text}

You are Agent {agent_name}.

Make your own independent proposal based on the dialogue history.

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

Decide one final action to send to the Judge: either GUESS or QUESTION.

Maintain and update:
1. action_distribution
2. candidate_distribution (specific person names)
3. question_ranking
4. discussion — one entry per agent (A, B, C)

Rules:
- Output JSON only.
- Do not output reasoning.
- The hidden entity is a specific real person from the Celebrities dataset.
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
