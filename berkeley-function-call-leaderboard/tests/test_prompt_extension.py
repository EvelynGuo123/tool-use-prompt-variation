import ast
import importlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from openai import OpenAI

from bfcl_eval.constants.eval_config import PACKAGE_ROOT
from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
from bfcl_eval.prompt_pilot import (
    PILOT_DIR, VARIANTS, build_entries, load_pilot, pilot_fingerprint, read_jsonl,
)
from bfcl_eval.prompt_results import failure_turn, prefix_fingerprint, summarize_results


SUITE = PILOT_DIR.parent / "prompt_extension/suite.json"


class ExtensionTests(unittest.TestCase):
    def test_seven_disjoint_domains_change_only_the_selected_user_message(self):
        suite, sources = load_pilot(SUITE)
        old, _ = load_pilot()
        self.assertEqual(len(suite["tasks"]), 7)
        self.assertTrue({t["source_id"] for t in suite["tasks"]}.isdisjoint(
            {t["source_id"] for t in old["tasks"]}))
        self.assertEqual({t["domain"] for t in suite["tasks"]},
                         {"message", "social", "ticket", "travel", "budget", "trading", "file"})
        self.assertEqual({t["target_turn"] for t in suite["tasks"]}, {2, 3, 4, 5})
        selected = [sources[t["source_id"]] for t in suite["tasks"]]
        self.assertEqual(sum("GorillaFileSystem" in r["involved_classes"] for r in selected), 1)
        self.assertFalse(any("VehicleControlAPI" in r["involved_classes"] for r in selected))
        for variant in VARIANTS:
            for entry, task in zip(build_entries(variant, path=SUITE), suite["tasks"]):
                expected = deepcopy(sources[task["source_id"]])
                expected["question"][task["target_turn"] - 1][0]["content"] = task["variants"][variant]
                self.assertEqual(entry, expected)

    def test_exports_match_and_generation_preserves_utf8_and_state(self):
        for variant in VARIANTS:
            raw = build_entries(variant, path=SUITE)
            expanded = build_entries(variant, path=SUITE, with_tools=True, utf8_inputs=True)
            self.assertEqual(read_jsonl(SUITE.parent / f"tasks_{variant}.jsonl"), raw)
            for plain, full in zip(raw, expanded):
                restored = deepcopy(full)
                functions = restored.pop("function")
                self.assertTrue(functions)
                self.assertEqual(restored, plain)
        original = build_entries("original", path=SUITE)
        self.assertIn("\u2014", next(r for r in original if r["id"] == "multi_turn_base_134")["question"][1][0]["content"])

    def test_reference_calls_pass_all_twenty_eight_conversations(self):
        gold = {e["id"]: e["ground_truth"] for e in read_jsonl(
            PACKAGE_ROOT / "data/possible_answer/BFCL_v4_multi_turn_base.json")}
        for variant in VARIANTS:
            for entry in build_entries(variant, path=SUITE):
                calls = gold[entry["id"]]
                with self.subTest(variant=variant, task=entry["id"]):
                    result = multi_turn_checker([[turn] for turn in calls], calls, deepcopy(entry),
                                                "multi_turn_base", "extension_gold_" + uuid4().hex)
                    self.assertTrue(result["valid"], result)

    def test_reference_trajectories_execute_without_errors(self):
        gold = {e["id"]: e["ground_truth"] for e in read_jsonl(
            PACKAGE_ROOT / "data/possible_answer/BFCL_v4_multi_turn_base.json")}
        for entry in build_entries("original", path=SUITE):
            name = "extension_no_errors_" + uuid4().hex
            for number, calls in enumerate(gold[entry["id"]], 1):
                results, _ = execute_multi_turn_func_call(
                    calls, deepcopy(entry["initial_config"]), entry["involved_classes"],
                    name, entry["id"], is_evaL_run=True)
                for result in results:
                    with self.subTest(task=entry["id"], turn=number):
                        self.assertNotIn("Error during execution:", result)
                        try:
                            response = json.loads(result)
                        except (ValueError, TypeError):
                            continue
                        if isinstance(response, dict):
                            self.assertFalse(response.get("error"), response)
                            self.assertIsNot(response.get("success"), False)

    def test_extension_plan_uses_separate_namespace_and_all_models_without_key(self):
        from bfcl_eval.scripts import prompt_pilot as runner
        output = io.StringIO()
        with patch.object(sys, "argv", ["prompt_pilot", "--suite", "extension"]), \
                patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}), redirect_stdout(output):
            runner.main()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["stage"], "plan")
        self.assertEqual(plan["complete_conversations"], 28)
        self.assertEqual(len(plan["models"]), 4)
        self.assertIn("prompt_extension", plan["result_dir"])
        self.assertIn("v2_r1", plan["result_dir"])
        self.assertNotEqual(plan["pilot_sha256"], pilot_fingerprint())

    def test_failure_indices_and_prefix_ids(self):
        self.assertEqual(failure_turn({"details": {"execution_result": [{}, {}]}}), 2)
        self.assertEqual(failure_turn({"error_message": "Execution mismatch for turn 2."}), 3)
        self.assertIsNone(failure_turn({"error_type": "multi_turn:force_terminated"}))
        def turn(call_id):
            messages = [{"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": "get_watchlist", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": call_id, "content": "[]"},
                        {"role": "user", "content": "Buy it."}]
            return {"step_0": [{"role": "inference_input", "content": {"message": repr(messages)}}]}
        self.assertEqual(prefix_fingerprint(turn("call_a")), prefix_fingerprint(turn("call_b")))

    def test_summary_distinguishes_masked_improvements_and_prior_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp);result = base / "result";score = base / "score";model = "test-FC"
            (result / model / "multi_turn").mkdir(parents=True)
            (score / model / "multi_turn").mkdir(parents=True)
            tasks = [{"source_id": name, "target_turn": 2} for name in ["before", "at", "after", "passed"]]
            rows = [{"id": t["source_id"], "result": [[], [], []], "inference_log": []} for t in tasks]
            scores = [{"accuracy": 0.25, "correct_count": 1, "total_count": 4}]
            for name, count in [("before", 1), ("at", 2), ("after", 3)]:
                scores.append({"id": name, "error": {"error_type": "multi_turn:instance_state_mismatch",
                                                     "execution_result": [{}] * count}})
            (result / model / "pilot_run.json").write_text(json.dumps({"pilot_sha256": "suite", "dataset_sha256": "dataset"}))
            (result / model / "multi_turn/BFCL_v4_multi_turn_base_result.json").write_text("\n".join(map(json.dumps, rows)))
            (score / model / "multi_turn/BFCL_v4_multi_turn_base_score.json").write_text("\n".join(map(json.dumps, scores)))
            report = summarize_results(result, score, [model], {"name": "test", "tasks": tasks}, "original", "suite", "dataset")
            cases = {c["task_id"]: c for c in report["models"][0]["cases"]}
            self.assertIsNone(cases["before"]["rewrite_turn_passed"])
            self.assertFalse(cases["at"]["rewrite_turn_passed"])
            self.assertTrue(cases["after"]["rewrite_turn_passed"])
            self.assertTrue(cases["passed"]["rewrite_turn_passed"])

    def test_full_extension_generation_evaluation_and_summary_with_mock_http(self):
        from bfcl_eval import _llm_response_generation as generation
        from bfcl_eval.model_handler.api_inference.openrouter import OpenRouterHandler
        from bfcl_eval.scripts import prompt_pilot as runner

        gold = {e["id"]: e["ground_truth"] for e in read_jsonl(
            PACKAGE_ROOT / "data/possible_answer/BFCL_v4_multi_turn_base.json")}
        replies_by_prompt = {}
        for entry in build_entries("information_order", path=SUITE):
            replies = []
            methods = {}
            for class_name in entry["involved_classes"]:
                cls = getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name]), class_name)
                methods.update({name: method for name, method in inspect.getmembers(cls, inspect.isfunction)})
            for calls in gold[entry["id"]]:
                tools = []
                for call in calls:
                    tree = ast.parse(call, mode="eval").body
                    args = [ast.literal_eval(a) for a in tree.args]
                    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in tree.keywords}
                    bound = inspect.signature(methods[tree.func.id]).bind(None, *args, **kwargs)
                    params = {k: v for k, v in bound.arguments.items() if k != "self"}
                    tools.append({"id": f"call_{entry['id']}_{len(replies)}_{len(tools)}", "type": "function",
                                  "function": {"name": tree.func.id, "arguments": json.dumps(params)}})
                replies.extend([{"role": "assistant", "content": None, "tool_calls": tools},
                                {"role": "assistant", "content": "Done."}])
            replies_by_prompt[entry["question"][0][0]["content"]] = replies
        expected_requests = sum(len(queue) for queue in replies_by_prompt.values())
        requests = []
        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            first_query = next(m["content"] for m in body["messages"] if m["role"] == "user")
            message = replies_by_prompt[first_query].pop(0)
            return httpx.Response(200, json={
                "id": "offline-extension-id", "object": "chat.completion", "created": 0,
                "model": "deepseek/deepseek-v3.2", "provider": "OfflineProvider",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "cost": 0.0001}})
        def build_handler(model, temperature):
            handler = OpenRouterHandler("deepseek/deepseek-v3.2", temperature, model, True)
            handler.model_name_underline_replaced += "_" + uuid4().hex
            handler.client.close()
            handler.client = OpenAI(api_key="offline", base_url="https://extension.test/v1", max_retries=0,
                                    http_client=httpx.Client(transport=httpx.MockTransport(respond)))
            self.addCleanup(handler.client.close)
            return handler
        model = "openrouter-deepseek-v3.2-FC"
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp);suite_folder = base / "experiments/prompt_extension"
            suite_folder.mkdir(parents=True);shutil.copy2(SUITE, suite_folder / "suite.json")
            args = ["prompt_pilot", "--suite", "extension", "--variant", "information_order", "--models", model]
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "offline"}), \
                    patch("dotenv.load_dotenv", return_value=False), \
                    patch.object(runner, "PILOT_DIR", base / "experiments/prompt_pilot"), \
                    patch.object(generation, "build_handler", side_effect=build_handler), \
                    redirect_stdout(io.StringIO()):
                for stage in ["generate", "evaluate", "summarize"]:
                    with patch.object(sys, "argv", args + ["--stage", stage]):
                        runner.main()
            self.assertEqual(len(requests), expected_requests)
            self.assertTrue(all(not queue for queue in replies_by_prompt.values()))
            report_path = base / "result/prompt_extension/v2_r1/summary/information_order.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["models"][0]["score"]["correct_count"], 7)
            self.assertTrue(all(c["rewrite_turn_passed"] for c in report["models"][0]["cases"]))
            self.assertNotIn("offline-extension-id", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
