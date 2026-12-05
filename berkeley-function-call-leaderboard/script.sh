#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pilot_python="${PILOT_PYTHON:-python}"
pilot_mode="${1:-run}"
if [[ "$pilot_mode" != "run" && "$pilot_mode" != "--plan" ]]; then
    echo "Usage: bash script.sh [--plan]" >&2
    exit 2
fi

for pilot_variant in original paraphrase information_order sentence_structure; do
    if [[ "$pilot_mode" == "--plan" ]]; then
        "$pilot_python" -m bfcl_eval.scripts.prompt_pilot --stage plan --variant "$pilot_variant"
    else
        "$pilot_python" -m bfcl_eval.scripts.prompt_pilot --stage generate --variant "$pilot_variant"
        "$pilot_python" -m bfcl_eval.scripts.prompt_pilot --stage evaluate --variant "$pilot_variant"
    fi
done
