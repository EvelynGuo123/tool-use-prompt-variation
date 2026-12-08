#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

prompt_python="${PROMPT_PYTHON:-python}"
prompt_label="${PROMPT_RUN_LABEL:-v2_r1}"
prompt_repetitions="${PROMPT_REPETITIONS:-1}"
read -r -a prompt_models <<< "${PROMPT_MODELS:-openrouter-deepseek-v3.2-FC openrouter-glm-4.7-FC openrouter-gpt-5.1-FC openrouter-claude-sonnet-5.5-FC}"
read -r -a prompt_variants <<< "${PROMPT_VARIANTS:-original paraphrase information_order sentence_structure}"
prompt_mode="${1:---plan}"
if (( $# > 1 )); then echo 'Expected one mode argument.' >&2; exit 2; fi
case "$prompt_mode" in
    --plan) prompt_stages=(plan) ;;
    --run) prompt_stages=(generate evaluate summarize) ;;
    --evaluate-only) prompt_stages=(evaluate summarize) ;;
    --summarize) prompt_stages=(summarize) ;;
    *) echo 'Usage: bash run_prompt_extension.sh [--plan|--run|--evaluate-only|--summarize]' >&2; exit 2 ;;
esac
if [[ ! "$prompt_label" =~ ^[A-Za-z0-9_-]+$ || ! "$prompt_repetitions" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Invalid PROMPT_RUN_LABEL or PROMPT_REPETITIONS.' >&2; exit 2
fi
if (( prompt_repetitions > 10 )); then echo 'At most 10 repetitions per invocation.' >&2; exit 2; fi
prompt_count=$((7 * ${#prompt_models[@]} * ${#prompt_variants[@]} * prompt_repetitions))
echo "Extension: $prompt_count complete conversations; mode=$prompt_mode. Only generate calls models."
for ((prompt_rep=1; prompt_rep<=prompt_repetitions; prompt_rep++)); do
    prompt_current_label="$prompt_label"
    if (( prompt_repetitions > 1 )); then prompt_current_label="${prompt_label}_rep${prompt_rep}"; fi
    for prompt_variant in "${prompt_variants[@]}"; do
        for prompt_stage in "${prompt_stages[@]}"; do
            echo "[$prompt_current_label / $prompt_variant] $prompt_stage"
            if ! "$prompt_python" -m bfcl_eval.scripts.prompt_pilot --suite extension --stage "$prompt_stage" --variant "$prompt_variant" --run-label "$prompt_current_label" --models "${prompt_models[@]}"; then
                echo "Extension $prompt_stage failed: $prompt_current_label / $prompt_variant." >&2; exit 1
            fi
        done
    done
done
echo 'Results: result/prompt_extension/<label>/<variant>/<model>/'
echo 'Scores: score/prompt_extension/<label>/<variant>/<model>/multi_turn/'
echo 'Diagnostics: result/prompt_extension/<label>/summary/<variant>.json'
