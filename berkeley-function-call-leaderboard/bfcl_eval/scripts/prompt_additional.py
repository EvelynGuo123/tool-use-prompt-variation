"""Plan, generate, score, or summarize one prompt-suite variant per process."""

import argparse
import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from bfcl_eval.prompt_pilot import (
    PILOT_DIR, VARIANTS, build_entries, export_datasets, load_pilot,
    pilot_fingerprint, read_jsonl,
)


MODELS = (
    "openrouter-deepseek-v3.2-FC", "openrouter-glm-4.7-FC",
    "openrouter-gpt-5.1-FC", "openrouter-claude-sonnet-5.5-FC",
)


def validate_results(results, expected_ids):
    ids = [entry["id"] for entry in results]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Incomplete/duplicate task results; finish generation before scoring.")
    errors = [entry["id"] for entry in results if not isinstance(entry.get("result"), list)]
    if errors:
        raise RuntimeError(
            f"Inference/API error for {errors}. Inspect the saved errors before continuing; "
            "use a new --run-label for a corrected run."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["additional"], default="additional")
    parser.add_argument("--stage", choices=["plan", "prepare", "generate", "evaluate", "summarize"], default="plan")
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--models", choices=MODELS, nargs="+")
    parser.add_argument("--run-label")
    args = parser.parse_args()
    if args.models is None:
        args.models = list(MODELS[:2] if args.suite == "pilot" else MODELS)
    if len(args.models) != len(set(args.models)):
        parser.error("--models must not contain duplicates")
    experiment_dir = PILOT_DIR if args.suite == "pilot" else PILOT_DIR.parent / "prompt_additional"
    source_path = None if args.suite == "pilot" else experiment_dir / "suite.json"
    pilot, _ = load_pilot(source_path)
    if args.run_label is None:
        args.run_label = pilot.get("default_run_label", "r1")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_label):
        parser.error("--run-label must contain only letters, digits, underscores, or hyphens")
    entries = build_entries(args.variant, path=source_path)
    dataset_hash = hashlib.sha256(
        json.dumps(entries, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    namespace = "prompt_" + args.suite
    result_dir = PILOT_DIR.parents[1] / "result" / namespace / args.run_label / args.variant
    score_dir = PILOT_DIR.parents[1] / "score" / namespace / args.run_label / args.variant
    plan = {
        "stage": args.stage, "suite": args.suite, "variant": args.variant, "models": args.models,
        "task_ids": [entry["id"] for entry in entries],
        "complete_conversations": len(entries) * len(args.models),
        "result_dir": str(result_dir), "score_dir": str(score_dir),
        "pilot_sha256": pilot_fingerprint(source_path),
        "dataset_sha256": dataset_hash,
        "note": "Only generate makes paid API requests. One variant per process isolates simulator state.",
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.stage == "prepare":
        export_datasets(source_path)
        print(f"Exported {len(VARIANTS)} datasets to {experiment_dir}")
        return
    if args.stage == "plan":
        return
    if args.stage == "summarize":
        from bfcl_eval.prompt_results import summarize_results
        report = summarize_results(
            result_dir, score_dir, args.models, pilot, args.variant,
            pilot_fingerprint(source_path), dataset_hash,
        )
        summary_path = result_dir.parent / "summary" / f"{args.variant}.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved diagnostics: {summary_path}")
        return

    from dotenv import load_dotenv
    from bfcl_eval.constants.eval_config import DOTENV_PATH
    from bfcl_eval import _llm_response_generation as generation
    load_dotenv(DOTENV_PATH, override=True)

    if args.stage == "generate":
        entries = build_entries(
            args.variant, with_tools=True, path=source_path,
            utf8_inputs=args.suite == "additional",
        )
        # Standard API inference setup from BFCL's main generation entry point.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        for model in args.models:
            folder = result_dir / model
            folder.mkdir(parents=True, exist_ok=True)
            manifest_path = folder / "pilot_run.json"
            manifest = {
                "pilot_sha256": pilot_fingerprint(source_path), "variant": args.variant,
                "dataset_sha256": dataset_hash,
                "model": model, "task_ids": plan["task_ids"], "temperature": 0,
                "max_tokens": os.getenv("OPENROUTER_MAX_TOKENS") or "2048",
                "reasoning_enabled": os.getenv("OPENROUTER_REASONING_ENABLED") or "false",
                "reasoning_effort": os.getenv("OPENROUTER_REASONING_EFFORT") or "low",
                "provider_overrides": os.getenv("OPENROUTER_PROVIDERS") or "{}",
            }
            if args.suite == "additional":
                manifest.update(suite="additional", task_text_encoding="utf-8",
                                protocol="independent_full_conversation")
            if manifest_path.exists():
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                if previous != manifest:
                    raise ValueError("Pilot/settings changed. Use a new --run-label instead of mixing runs.")
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            config = SimpleNamespace(
                result_dir=result_dir, allow_overwrite=False, run_ids=True,
                temperature=0, num_threads=1, include_input_log=True, exclude_state_log=False,
            )
            pending = generation.collect_test_cases(config, model, ["multi_turn_base"], deepcopy(entries))
            if pending:
                generation.generate_results(config, model, pending)
            else:
                print(f"Already generated: {model}; no paid requests.")
            files = list((folder / "multi_turn").glob("*_multi_turn_base_result.json"))
            if len(files) != 1:
                raise ValueError(f"Expected one generated result file for {model}.")
            validate_results(read_jsonl(files[0]), plan["task_ids"])
        return

    from bfcl_eval.eval_checker.eval_runner import multi_turn_runner
    from bfcl_eval.utils import load_ground_truth_entry
    questions = {entry["id"]: entry for entry in entries}
    gold = {entry["id"]: entry for entry in load_ground_truth_entry("multi_turn_base")}
    for model in args.models:
        folder = result_dir / model
        manifest = json.loads((folder / "pilot_run.json").read_text(encoding="utf-8"))
        if (manifest["pilot_sha256"] != pilot_fingerprint(source_path)
                or manifest["variant"] != args.variant
                or manifest["dataset_sha256"] != dataset_hash):
            raise ValueError("Results belong to a different pilot revision/variant.")
        files = list((folder / "multi_turn").glob("*_multi_turn_base_result.json"))
        if len(files) != 1:
            raise ValueError(f"Expected one result file for {model}; run generate first.")
        results = read_jsonl(files[0])
        ids = [entry["id"] for entry in results]
        validate_results(results, questions)
        handler = generation.build_handler(model, 0)
        try:
            multi_turn_runner(
                handler, results, [deepcopy(questions[key]) for key in ids],
                [gold[key] for key in ids], model, "multi_turn_base", score_dir,
            )
        finally:
            handler.client.close()
        print(f"Scored {model} locally: {score_dir / model}")


if __name__ == "__main__":
    main()
