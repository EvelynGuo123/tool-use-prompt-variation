# Prompt Variation in Multi-Turn Tool Use

This project studies how linguistic variations in user instructions affect tool use across **12 tasks** from the Berkeley Function Calling Leaderboard (BFCL). Four models are evaluated with original prompts and three variations: paraphrasing, information reordering, and sentence restructuring. Tools operate on simulated state; model inference uses OpenRouter.

## 1. Environment setup

Use Python 3.10. From the repository root:

```bash
cd berkeley-function-call-leaderboard
conda create -n BFCL python=3.10 -y
conda activate BFCL
python -m pip install -e .
```

The configuration commands below assume this directory. Dependencies are listed in [pyproject.toml](berkeley-function-call-leaderboard/pyproject.toml).

## 2. Configure `.env`

Copy the [template](berkeley-function-call-leaderboard/bfcl_eval/.env.example) to `.env` in the BFCL directory:

```powershell
Copy-Item bfcl_eval/.env.example .env
```

For Bash, use `cp bfcl_eval/.env.example .env`. Set your own key and keep the experiment defaults:

```dotenv
OPENROUTER_API_KEY=YOUR_OPENROUTER_KEY
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MAX_TOKENS=2048
OPENROUTER_TIMEOUT=120
OPENROUTER_REASONING_ENABLED=false
OPENROUTER_REASONING_EFFORT=low
```

A single OpenRouter key supports all four models. Separate vendor keys and a SerpAPI key are not required for these tasks. The real `.env` is excluded from Git.

| Model | BFCL model ID | Reasoning / temperature |
| --- | --- | --- |
| DeepSeek V3.2 | `openrouter-deepseek-v3.2-FC` | Disabled / 0 |
| GLM 4.7 | `openrouter-glm-4.7-FC` | Disabled / 0 |
| GPT-5.1 | `openrouter-gpt-5.1-FC` | Low effort / omitted |
| Claude Sonnet 5.5 | `openrouter-claude-sonnet-5.5-FC` | Low effort / omitted |

Providers are pinned to OpenAI, Anthropic, and DeepInfra FP4 for DeepSeek/GLM, with fallbacks disabled. The reasoning-enabled flag applies to DeepSeek/GLM; GPT/Claude use the effort setting. The token limit applies to each API response.

## 3. Tasks and prompts

Task definitions, rewrites, and complete prompt exports are in [experiments/](berkeley-function-call-leaderboard/experiments/). Each task changes one user message while retaining the other turns, tool definitions, initial state, and BFCL reference answers. Rewrites aim to preserve the task goal, constraints, and required operation order.

| Focus domain | Task | User turns | Rewritten turn (1-based) | Target behavior |
| --- | --- | --- | --- | --- |
| File operations | `multi_turn_base_6` | 5 | 5 | Save the preceding word count to a new file in shared. |
| File operations | `multi_turn_base_40` | 4 | 2 | Copy a report into Reports while retaining the original. |
| Vehicle control | `multi_turn_base_66` | 4 | 2 | Refill the tank to 40 gallons in total. |
| Trading | `multi_turn_base_107` | 5 | 2 | Buy 50 Zeta Corp shares at the prevailing market price. |
| Ticket closure | `multi_turn_base_119` | 4 | 4 | Close the specified outstanding support ticket. |
| Trading | `multi_turn_base_134` | 3 | 2 | Inspect a recent order and cancel it conditionally. |
| Message operations | `multi_turn_base_138` | 5 | 5 | Retract the specific message sent in the preceding turn. |
| Insurance | `multi_turn_base_155` | 2 | 2 | Purchase comprehensive insurance for $120 using the previous payment card. |
| Airfare lookup | `multi_turn_base_157` | 3 | 3 | Retrieve business-class airfare using the previously identified airport. |
| Travel cancellation | `multi_turn_base_158` | 3 | 3 | Cancel the flight reservation just created. |
| Budget/conversion | `multi_turn_base_164` | 4 | 2 | Convert a Yuan budget to US Dollars and set the equivalent limit. |
| Social posting/retweeting | `multi_turn_base_175` | 2 | 2 | Publish the specified tweet with its hashtag, then retweet the new post. |

Definition files (`pilot.json` and `suite.json`) identify the modified turn and its four messages; `tasks_<variant>.jsonl` files contain the full task records. Original BFCL tasks and reference calls are under `bfcl_eval/data/` and `bfcl_eval/data/possible_answer/`.

Based on BFCL from Gorilla. The [upstream documentation](berkeley-function-call-leaderboard/README.md) and [license](LICENSE) are retained.
