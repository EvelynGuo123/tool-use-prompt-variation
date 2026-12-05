#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pilot_python="${PILOT_PYTHON:-python}"
pilot_run_label="${PILOT_RUN_LABEL:-r1}"
pilot_mode="${1:-run}"
if (( $# > 1 )) || [[ "$pilot_mode" != "run" && "$pilot_mode" != "--plan" && "$pilot_mode" != "--evaluate-only" ]]; then
    echo "Usage: bash run_pilot_gpt_claude.sh [--plan|--evaluate-only]" >&2
    exit 2
fi
if [[ ! "$pilot_run_label" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "PILOT_RUN_LABEL must contain only letters, digits, underscores, or hyphens." >&2
    exit 2
fi

pilot_models=(openrouter-gpt-5.1-FC openrouter-claude-sonnet-5.5-FC)
pilot_stages=(generate evaluate)
if [[ "$pilot_mode" == "--plan" ]]; then pilot_stages=(plan); fi
if [[ "$pilot_mode" == "--evaluate-only" ]]; then pilot_stages=(evaluate); fi

# Fresh Python processes isolate simulator state between prompt variants.
# Matching saved generations are reused; a new label creates an independent run.
echo "GPT/Claude pilot: run=$pilot_run_label; 3 tasks x 4 versions x 2 models = 24 conversations."
for pilot_variant in original paraphrase information_order sentence_structure; do
    for pilot_stage in "${pilot_stages[@]}"; do
        echo "[$pilot_run_label / $pilot_variant] $pilot_stage"
        if ! "$pilot_python" -m bfcl_eval.scripts.prompt_pilot --stage "$pilot_stage" --variant "$pilot_variant" --run-label "$pilot_run_label" --models "${pilot_models[@]}"; then
            echo "Pilot $pilot_stage failed: $pilot_variant (run $pilot_run_label). Inspect the error before continuing." >&2
            exit 1
        fi
    done
done

echo "Results: result/prompt_pilot/$pilot_run_label/<variant>/<model>/"
echo "Scores:  score/prompt_pilot/$pilot_run_label/<variant>/<model>/multi_turn/"
