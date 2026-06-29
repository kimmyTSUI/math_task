# math_task

从 [geotry](https://github.com/) 提取的数学解题框架，保留两个核心流程：

| 模式 | 说明 |
|------|------|
| **Single + self-reflection** | 第 1 轮独立解题，第 2–5 轮自我反思，可自主 `submit` |
| **MAS structured debate** | 3 agent 独立求解 → 规则型协调者主持辩论（challenge / full discussion / silent update / final vote），最多 5 轮 |

不包含 Geometry 20 Questions 游戏、coordinator/real 辩论模式及历史实验结果。

## 快速开始

```bash
cd ~/Desktop/math_task
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入 API key
```

## 运行

**Single（自我反思，默认 5 轮）：**

```bash
python3 main.py --mode single \
  --entities data/mathverse_data/testmini_text_only_mixed200.json \
  --workers 4 \
  --results-dir results/my_single_run
```

**MAS（structured 辩论）：**

```bash
python3 main.py --mode mas \
  --entities data/mathverse_data/testmini_text_only_mixed200.json \
  --debate-mode structured \
  --workers 4 \
  --results-dir results/my_mas_run
```

**评测：**

```bash
python3 eval_mathverse.py results/my_single_run/singleResult.jsonl --dedup
python3 eval_mathverse.py results/my_mas_run/masResult.jsonl --dedup --show-errors
```

**补跑缺失样本：**

```bash
python3 scripts/rerun_missing.py --mode single \
  --entities data/mathverse_data/testmini_text_only_mixed200.json \
  --results-dir results/my_single_run
```

## 数据集

| 文件 | 说明 |
|------|------|
| `data/mathverse_data/testmini_text_only_mixed200.json` | MathVerse text-only 200 题（MC 100 + FF 100） |
| `data/AQuA200.jsonl` | AQuA 风格 200 题（可选） |

## 目录结构

```
math_task/
├── main.py              # CLI 入口
├── config.py            # 配置（默认 structured MAS）
├── eval_mathverse.py    # 评测脚本
├── agents/              # SingleAgent, MASDebate, LLMClient
├── prompts/             # 求解 / 反思 / structured 辩论 prompt
├── utils/               # 解析、共识、样本选择
├── data/                # 数据集
├── scripts/             # rerun_missing.py
└── results/             # 运行输出
```

## 与 geotry 的差异

- 默认数据集改为 `testmini_text_only_mixed200.json`
- `MAS_DEBATE_MODE` 锁定为 `structured`（config 加载时校验）
- 移除 Geometry3K 游戏数据与 `results/` 历史实验
- `requirements.txt` 仅保留运行时依赖
