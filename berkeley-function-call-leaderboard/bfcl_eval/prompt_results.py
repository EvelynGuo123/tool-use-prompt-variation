"""Offline diagnostics for saved prompt-suite conversations and official scores."""

import ast
import hashlib
import json
import re
from collections import Counter

from bfcl_eval.prompt_pilot import read_jsonl


def failure_turn(error):
    executions = error.get("execution_result", error.get("details", {}).get("execution_result"))
    if isinstance(executions, list) and executions:
        return len(executions)
    # BFCL's response-check messages use zero-based turn indices.
    match = re.search(r"\bturn (\d+)\b", str(error.get("error_message", "")))
    return int(match.group(1)) + 1 if match else None


def prefix_fingerprint(turn):
    inputs = next((e["content"] for e in turn.get("step_0", [])
                   if e.get("role") == "inference_input"), {})
    try:
        messages = ast.literal_eval(inputs["message"])[:-1]
        for message in messages:
            message.pop("tool_call_id", None)
            for call in message.get("tool_calls", []):
                call.pop("id", None)
        encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    except (KeyError, TypeError, ValueError, SyntaxError):
        return None


def summarize_results(result_dir, score_dir, models, suite, variant, fingerprint, dataset_hash):
    targets = {task["source_id"]: task["target_turn"] for task in suite["tasks"]}
    report = {"schema_version": 1, "experiment_name": suite["name"], "variant": variant,
              "suite_sha256": fingerprint, "dataset_sha256": dataset_hash, "models": []}
    for model in models:
        folder = result_dir / model
        manifest = json.loads((folder / "pilot_run.json").read_text(encoding="utf-8"))
        if manifest["pilot_sha256"] != fingerprint or manifest["dataset_sha256"] != dataset_hash:
            raise ValueError("Results belong to a different suite revision.")
        rows = read_jsonl(folder / "multi_turn/BFCL_v4_multi_turn_base_result.json")
        scores = read_jsonl(score_dir / model / "multi_turn/BFCL_v4_multi_turn_base_score.json")
        ids = [row["id"] for row in rows]
        failures = {row["id"]: row for row in scores[1:]}
        if (len(ids) != len(set(ids)) or set(ids) != set(targets)
                or not set(failures) <= set(ids)
                or len(failures) != len(scores) - 1
                or scores[0]["total_count"] != len(ids)
                or scores[0]["correct_count"] != len(ids) - len(failures)):
            raise ValueError("Incomplete, duplicate, or inconsistent results/scores.")
        item = {"model": model, "score": scores[0], "effective_request_settings": [],
                "request_count": 0, "logged_cost_usd": 0, "requests_without_cost": 0,
                "first_failure_phase_counts": {}, "cases": []}
        phases = Counter()
        for row in rows:
            if not isinstance(row.get("result"), list):
                raise RuntimeError("Inference/API errors must be inspected before summarizing.")
            task_id = row["id"]
            target = targets[task_id]
            error = failures.get(task_id, {}).get("error", {})
            failed_at = failure_turn(error)
            phase = ("passed" if task_id not in failures else
                     "unknown" if failed_at is None else
                     "before_rewrite" if failed_at < target else
                     "at_rewrite" if failed_at == target else "after_rewrite")
            phases[phase] += 1
            turns = [t for t in row.get("inference_log", [])
                     if isinstance(t, dict) and "begin_of_turn_query" in t]
            case = {"task_id": task_id, "passed": task_id not in failures,
                    "rewrite_turn_1based": target, "first_failure_turn_1based": failed_at,
                    "first_failure_phase": phase,
                    "rewrite_turn_passed": (None if phase in {"unknown", "before_rewrite"}
                                            else phase in {"passed", "after_rewrite"}),
                    "error_type": error.get("error_type"),
                    "state_difference_keys": list(error.get("details", {}).get("differences", {})),
                    "pre_rewrite_history_sha256_ignoring_call_ids": (
                        prefix_fingerprint(turns[target - 1]) if len(turns) >= target else None),
                    "tool_names_by_turn": [], "turns_without_tool_calls_1based": [],
                    "empty_response_notices": 0, "blank_assistant_responses": 0,
                    "decode_errors": 0, "finish_reasons": {}, "request_count": 0,
                    "logged_cost_usd": 0, "requests_without_cost": 0}
            for number, outputs in enumerate(row["result"], 1):
                calls = [next(iter(call)) for step in outputs if isinstance(step, list) for call in step]
                case["tool_names_by_turn"].append(calls)
                if not calls:
                    case["turns_without_tool_calls_1based"].append(number)
            finishes = Counter()
            for turn in turns:
                for key, events in turn.items():
                    if not key.startswith("step_"):
                        continue
                    for event in events:
                        role = event.get("role")
                        if role == "inference_input":
                            meta = event["content"].get("openrouter", {})
                            settings = {k: meta.get(k) for k in (
                                "requested_model", "requested_provider", "response_model",
                                "response_provider", "temperature", "max_tokens",
                                "reasoning_enabled", "reasoning_effort")}
                            if settings not in item["effective_request_settings"]:
                                item["effective_request_settings"].append(settings)
                            case["request_count"] += 1
                            if meta.get("cost_usd") is None:
                                case["requests_without_cost"] += 1
                            else:
                                case["logged_cost_usd"] += meta["cost_usd"]
                            finishes[meta.get("finish_reason", "unknown")] += 1
                        elif role == "assistant" and event.get("content") in (None, "", []):
                            case["blank_assistant_responses"] += 1
                        elif role == "handler_log":
                            case["empty_response_notices"] += "Empty response" in event.get("content", "")
                            case["decode_errors"] += "error" in event
            case["finish_reasons"] = dict(finishes)
            case["logged_cost_usd"] = round(case["logged_cost_usd"], 10)
            for key in ("request_count", "logged_cost_usd", "requests_without_cost"):
                item[key] += case[key]
            item["cases"].append(case)
        item["logged_cost_usd"] = round(item["logged_cost_usd"], 10)
        item["first_failure_phase_counts"] = dict(phases)
        report["models"].append(item)
    return report
