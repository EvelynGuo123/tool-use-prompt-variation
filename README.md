# Prompt Variation in Multi-Turn Tool Use

This project studies how equivalent user requests affect an LLM's tool use in multi-turn conversations. It uses the Berkeley Function Calling Leaderboard (BFCL) simulator and calls four models through OpenRouter.

The current pilot contains **3 tasks × 4 prompt versions × 4 models = 48 complete conversations**, with one run per condition. The repository includes the code, all four prompt versions, a compact results summary, and the original `r1` inference logs, run manifests, and official score files.

The [seven-task extension](#7-seven-task-extension) adds 112 evaluated conversations across seven additional tasks.

BFCL's file, vehicle, and trading tools operate on simulated state. Model generation makes paid OpenRouter requests.

## 1. Environment setup


Create a Conda environment. The existing experiments were run on Windows with Python 3.10:

```bash
conda create -n BFCL python=3.10 -y
conda activate BFCL
python -m pip install -e .
```




## 2. Configure `.env`

Copy the template into the BFCL working directory.

PowerShell:

```powershell
Copy-Item bfcl_eval/.env.example .env
```

Bash:

```bash
cp bfcl_eval/.env.example .env
```

Edit `.env` and fill in your own OpenRouter key:

```dotenv
OPENROUTER_API_KEY=REPLACE_WITH_YOUR_OPENROUTER_KEY
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MAX_TOKENS=2048
OPENROUTER_TIMEOUT=120
OPENROUTER_REASONING_ENABLED=false
OPENROUTER_REASONING_EFFORT=low
```

Only the OpenRouter key is needed for these four models; separate vendor keys are not required. These `multi_turn_base` tasks do not require a SerpAPI key. Keep the real `.env` local; it is ignored by Git.

The adapter uses these settings:

| Model | BFCL model ID | Effective reasoning / temperature |
| --- | --- | --- |
| DeepSeek V3.2 | `openrouter-deepseek-v3.2-FC` | Reasoning disabled; temperature 0 |
| GLM 4.7 | `openrouter-glm-4.7-FC` | Reasoning disabled; temperature 0 |
| GPT-5.1 | `openrouter-gpt-5.1-FC` | Low reasoning; temperature omitted |
| Claude Sonnet 5.5 | `openrouter-claude-sonnet-5.5-FC` | Low reasoning; temperature omitted |

The default providers are OpenAI, Anthropic, and DeepInfra FP4 for DeepSeek/GLM. Provider fallbacks are disabled. `OPENROUTER_REASONING_ENABLED=false` applies to DeepSeek/GLM; GPT/Claude use the reasoning-effort setting instead. The 2,048-token limit is per API response, not per conversation.

Effective settings are logged for every request. In particular, a runner manifest showing `temperature: 0` does not mean that parameter was sent to GPT/Claude.

## 3. Prompts and rewriting rules

The editable experiment definition is [experiments/prompt_pilot/pilot.json](berkeley-function-call-leaderboard/experiments/prompt_pilot/pilot.json). Each task specifies its source ID, rewritten turn, four messages, protected literals, and intended constraints.

| Task | User turns | Rewritten turn (1-based) | Target behavior |
| --- | --- | --- | --- |
| `multi_turn_base_6` | 5 | 5 | Save the preceding word count to a new file in `shared` |
| `multi_turn_base_66` | 4 | 2 | Refill to **40 gallons total**, accounting for existing fuel |
| `multi_turn_base_107` | 5 | 2 | Buy 50 Zeta Corp shares using the preceding market context |

The four versions are:

- **`original`**: unchanged BFCL user message.
- **`paraphrase`**: different wording with the same goal and constraints.
- **`information_order`**: rearranged clauses or information.
- **`sentence_structure`**: split or restructured sentences.

For each task, change **one user message only**. Preserve the other turns, tools, initial state, task ID, and reference answers. Preserve quantities, filenames, destinations, company names, and conditions. Do not add tool-specific hints or reveal values from hidden state or reference answers.


The concrete messages are in `pilot.json`; complete conversations, including unchanged turns and initial state, are also included in these exports:

| Version | Full task export |
| --- | --- |
| Original | [tasks_original.jsonl](berkeley-function-call-leaderboard/experiments/prompt_pilot/tasks_original.jsonl) |
| Paraphrase | [tasks_paraphrase.jsonl](berkeley-function-call-leaderboard/experiments/prompt_pilot/tasks_paraphrase.jsonl) |
| Information order | [tasks_information_order.jsonl](berkeley-function-call-leaderboard/experiments/prompt_pilot/tasks_information_order.jsonl) |
| Sentence structure | [tasks_sentence_structure.jsonl](berkeley-function-call-leaderboard/experiments/prompt_pilot/tasks_sentence_structure.jsonl) |

These exports are inspection copies; the runner constructs inputs from `pilot.json` and the original BFCL data. The raw inference logs additionally record the actual runtime user messages, assembled histories, and tool definitions. After editing the pilot, regenerate the exports:

```bash
python -m bfcl_eval.scripts.prompt_pilot --stage prepare
```

Original BFCL tasks are in `bfcl_eval/data/BFCL_v4_multi_turn_base.json`; reference calls are in `bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_base.json`.

## 4. Validate and run

Preview a condition without making model requests:

```bash
python -m bfcl_eval.scripts.prompt_pilot --stage plan --variant original
```

Run the offline checks; they use mocked HTTP responses and simulated tools:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The offline tests cover request handling, prompt invariants, and simulated execution/scoring. No GPU or locally hosted model is needed for the OpenRouter runs.

### Run one model and version

`generate` makes paid model requests for missing results. Matching saved generations are reused. `evaluate` scores saved outputs locally; configure `.env` first because it also initializes the handler.

```bash
python -m bfcl_eval.scripts.prompt_pilot --stage generate --variant original --models openrouter-deepseek-v3.2-FC --run-label r1
python -m bfcl_eval.scripts.prompt_pilot --stage evaluate --variant original --models openrouter-deepseek-v3.2-FC --run-label r1
```

Without `--models`, the runner selects DeepSeek and GLM. Ordinary `python -m bfcl_eval generate` uses the original BFCL dataset; use the `prompt_pilot` entry point for these rewrites.

### Run all four versions

PowerShell, using a process-scoped execution-policy override:

```powershell
# DeepSeek + GLM: preview, then generate and evaluate.
powershell -NoProfile -ExecutionPolicy Bypass -File .\script.ps1 -PlanOnly
powershell -NoProfile -ExecutionPolicy Bypass -File .\script.ps1

# GPT + Claude: preview, then generate and evaluate.
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pilot_gpt_claude.ps1 -PlanOnly
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pilot_gpt_claude.ps1
```

Bash / Git Bash:

```bash
bash script.sh --plan
bash script.sh
bash run_pilot_gpt_claude.sh --plan
bash run_pilot_gpt_claude.sh
```

Each pair runs 24 complete conversations across its two models. Running both pairs covers all 48 conversations; a conversation can require many API calls. The scripts stop on errors.

Each variant runs in a fresh Python process to avoid reusing BFCL's cached simulator instances. This isolates simulator state between variants, but does **not** freeze the conversation history before the rewritten turn.

### Independent repeats

Reusing a run label skips matching saved generations. Use a new label for an independent repeat, or after changing prompts/settings:

```bash
python -m bfcl_eval.scripts.prompt_pilot --stage generate --variant original --models openrouter-gpt-5.1-FC --run-label r2
python -m bfcl_eval.scripts.prompt_pilot --stage evaluate --variant original --models openrouter-gpt-5.1-FC --run-label r2
```

Repeat for each desired variant/model. The GPT/Claude wrapper also accepts PowerShell `-RunLabel r2`, or Bash `PILOT_RUN_LABEL=r2`. It supports `-EvaluateOnly` / `--evaluate-only` for local rescoring.

The shared repository includes the complete `r1` generations and manifests. With unchanged prompts/settings, generation under `r1` skips all archived results. A settings mismatch produces an error. Use a distinct label for new team runs; keep `r1` as the archived pilot. New labels such as `r2` are ignored by Git by default.

## 5. Where results live

The compact results are in [experiments/prompt_pilot/results/r1_summary.json](berkeley-function-call-leaderboard/experiments/prompt_pilot/results/r1_summary.json).

This file records scores for all 48 conversations, the rewritten and first failing turns, effective request settings, request counts, tool names by turn, empty-response notices, logged costs, and artifact fingerprints. It excludes full dialogue, credentials, generation IDs, and machine-specific paths.

The original `r1` files are also committed in their standard BFCL locations. Each of the four variants has subdirectories for all four models:

```text
result/prompt_pilot/<run-label>/<variant>/<model>/
    pilot_run.json
    multi_turn/BFCL_v4_multi_turn_base_result.json

score/prompt_pilot/<run-label>/<variant>/<model>/
    multi_turn/BFCL_v4_multi_turn_base_score.json
```

Browse the archived [raw results and manifests](berkeley-function-call-leaderboard/result/prompt_pilot/r1/) and [official scores](berkeley-function-call-leaderboard/score/prompt_pilot/r1/). There are 16 result files containing 48 conversations, 16 manifests, and 16 score files. Together they occupy approximately 21.7 MiB.


To rescore the archived original version for all four models without new model requests:

```bash
python -m bfcl_eval.scripts.prompt_pilot --stage evaluate --variant original --run-label r1 --models openrouter-deepseek-v3.2-FC openrouter-glm-4.7-FC openrouter-gpt-5.1-FC openrouter-claude-sonnet-5.5-FC
```


## 6. Current findings

Each cell below is whole-task accuracy over three tasks, with **one run per prompt version**:

| Version | DeepSeek V3.2 | GLM 4.7 | GPT-5.1 | Claude Sonnet 5.5 |
| --- | --- | --- | --- | --- |
| Original | 33.3% | 66.7% | 33.3% | 33.3% |
| Paraphrase | 0% | 100% | 33.3% | 33.3% |
| Information order | 0% | 66.7% | 33.3% | 33.3% |
| Sentence structure | 33.3% | 100% | 33.3% | 33.3% |

**Refueling shows the clearest changes in tool behavior.** GLM's original version added 40 gallons to an existing 10, producing 50. All three rewrites added the correct 30. Paraphrase and sentence structure passed the whole task; information order later failed on parking-brake state.

GPT's original, information-order, and sentence-structure versions asked the user for the existing fuel amount, despite having a fuel-status tool. Its paraphrase queried fuel and added 30 correctly. Claude added 30 in all versions; original, information order, and sentence structure also executed an earlier navigation request, which did not match BFCL's reference state at that turn. Claude's paraphrase omitted that navigation action.

Both GPT and Claude passed the refueling turn with paraphrase, then failed the next turn because they engaged the parking brake while the reference left it released. Their unchanged whole-task scores therefore hide changes at the rewritten turn.

**Earlier failures limit what we can learn from the file task.** GPT failed the unchanged first turn by creating the report outside `communal`. Claude failed the unchanged second turn because its file content used line breaks instead of the exact single-line reference text. DeepSeek also failed before rewritten turn 5 in every version. Later changes in file-saving behavior cannot explain those earlier failures.

**DeepSeek's stock-task accuracy drop does not establish a rewrite effect.** Its paraphrase and information-order conversations failed in unchanged turn 1, before the rewritten message in turn 2. GLM, GPT, and Claude passed this task in all four versions.



## 7. Seven-task extension

Seven additional BFCL tasks were evaluated with four prompt versions and four models: **112 conversations, one run per condition**. The exact prompts are in [suite.json](berkeley-function-call-leaderboard/experiments/prompt_extension/suite.json) and the adjacent `tasks_<variant>.jsonl` files.

| Focus domain | Task | User turns | Rewritten turn | Changed request |
| --- | --- | --- | --- | --- |
| Message operations | `multi_turn_base_138` | 5 | 5 | Retract the specific message sent in the preceding turn |
| Social posting/retweeting | `multi_turn_base_175` | 2 | 2 | Publish exact content with a hashtag, then retweet the new post |
| Ticket closure | `multi_turn_base_119` | 4 | 4 | Close the specified outstanding support ticket |
| Travel cancellation | `multi_turn_base_158` | 3 | 3 | Cancel the flight reservation just created |
| Budget/conversion | `multi_turn_base_164` | 4 | 2 | Convert a Yuan budget to its US-dollar equivalent and set the limit |
| Trading | `multi_turn_base_134` | 3 | 2 | Inspect a recent order and cancel it conditionally |
| File operations | `multi_turn_base_40` | 4 | 2 | Copy a report while retaining the original |

Results for `v2_r1`: [raw outputs and run settings](berkeley-function-call-leaderboard/result/prompt_extension/v2_r1/), [official BFCL scores](berkeley-function-call-leaderboard/score/prompt_extension/v2_r1/), and [per-task diagnostics](berkeley-function-call-leaderboard/result/prompt_extension/v2_r1/summary/).

The primary metric is **official BFCL whole-task accuracy over all seven tasks**, including failures before the rewritten turn. Diagnostics supplement this score without changing its criteria.

| Version | DeepSeek V3.2 | GLM 4.7 | GPT-5.1 | Claude Sonnet 5.5 |
| --- | --- | --- | --- | --- |
| Original | 28.6% | 100% | 57.1% | 42.9% |
| Paraphrase | 28.6% | 100% | 42.9% | 71.4% |
| Information order | 28.6% | 100% | 42.9% | 71.4% |
| Sentence structure | 14.3% | 85.7% | 85.7% | 57.1% |

Performance varied across models and prompt conditions. GLM passed 27 of 28 conversations, with its only failure under sentence restructuring. GPT scored highest with sentence restructuring, improving from 4/7 on the original prompts to 6/7, while Claude scored highest with paraphrase and information reordering, increasing from 3/7 to 5/7. DeepSeek remained at 2/7 for three conditions and fell to 1/7 with sentence restructuring. These patterns provide no evidence of a universally beneficial rewrite style. Model comparisons also reflect the specific tasks, providers, and reasoning configurations used in this experiment.

The location of a failure is essential to interpreting these scores. Of the 45 failed conversations, 40 first failed before the rewritten turn, four failed at that turn, and one failed afterward. Each condition regenerated the entire conversation, so earlier model responses and tool interactions could differ even when the earlier user messages were identical. Consequently, a difference in final accuracy can arise before the model encounters the modified request. The official BFCL scores retain all these failures; the additional diagnostics identify where they occurred.

GPT's sentence-structure improvement illustrates this limitation. Its two additional successes over the original condition were tasks 138 and 158. In task 138, the original run failed at turn 4, before the modified deletion request at turn 5: the model declined to send a message claiming that an order was completed while its status remained open. The sentence-structure run sent the requested text and subsequently completed the deletion. In task 158, the original run requested a complete passport number at turn 1, whereas the sentence-structure run used the supplied string for verification; the rewritten cancellation request appeared only at turn 3. Neither improvement can be attributed to the later rewrite.

Claude's order-cancellation results show a closer association with the changed request, together with a semantic confound. In task 134, paraphrase and information reordering led to cancellation of the pending order, while the original and sentence-structure conditions requested clarification. The pending order was a sell order, but the original request referred to shares "purchased." Claude interpreted that wording as identifying a buy order, which was already completed. Some rewrites replaced this phrase with neutral share-count wording, potentially changing the cue used to identify the intended order.

The social-media task provides another example of interpretation affecting execution. In task 175, Claude's original run published the tweet but withheld the retweet because it interpreted Robert's travel account as separate from the supplied "john" account. All three rewrite conditions published and retweeted using the supplied account, while acknowledging the absence of separate credentials. BFCL marked these executions as successful because they matched the reference behavior. The observed difference therefore involves how the model resolves an account ambiguity and chooses between clarification and action, as well as whether it completes the requested tool sequence.


## 8. Code map and attribution

| Component | Location under the BFCL directory |
| --- | --- |
| OpenRouter request/response adapter | `bfcl_eval/model_handler/api_inference/openrouter.py` |
| Model registration | `bfcl_eval/constants/model_config.py`, `bfcl_eval/constants/supported_models.py` |
| Pilot validation and task construction | `bfcl_eval/prompt_pilot.py` |
| Pilot generation/evaluation CLI | `bfcl_eval/scripts/prompt_pilot.py` |
| Offline failure-phase diagnostics | `bfcl_eval/prompt_results.py` |
| Tool documentation | `bfcl_eval/data/multi_turn_func_doc/` |
| Simulated tool implementations | `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/` |
| Offline checks | `tests/test_openrouter.py`, `tests/test_prompt_pilot.py`, `tests/test_prompt_extension.py` |

This repository contains the BFCL portion of [Gorilla](https://github.com/ShishirPatil/gorilla), with project-specific OpenRouter integration and prompt-variation experiments. The original BFCL documentation remains in [the package README](berkeley-function-call-leaderboard/README.md). Retain the upstream [license](LICENSE).
