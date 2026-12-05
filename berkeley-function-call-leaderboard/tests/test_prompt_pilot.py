"""Offline invariants, reference replay, and operation-order illustration."""

import ast
import io
import json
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

from bfcl_eval.prompt_pilot import PILOT_DIR, VARIANTS, build_entries, load_pilot, read_jsonl
from bfcl_eval.constants.eval_config import PACKAGE_ROOT
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system import GorillaFileSystem


class PromptPilotTests(unittest.TestCase):
    def test_only_one_user_message_changes_and_sources_remain_unchanged(self):
        pilot, sources = load_pilot()
        before = deepcopy(sources)
        for variant in VARIANTS:
            for entry, task in zip(build_entries(variant), pilot["tasks"]):
                expected = deepcopy(sources[task["source_id"]])
                expected["question"][task["target_turn"] - 1][0]["content"] = task["variants"][variant]
                self.assertEqual(entry, expected)
                restored = deepcopy(entry)
                restored["question"] = deepcopy(sources[entry["id"]]["question"])
                self.assertEqual(restored, sources[entry["id"]])
        self.assertEqual(sources, before)
        self.assertEqual(build_entries("original"), [sources[t["source_id"]] for t in pilot["tasks"]])

    def test_tool_definitions_are_identical_between_variants(self):
        baseline = build_entries("original", with_tools=True)
        for variant in VARIANTS[1:]:
            for a, b in zip(baseline, build_entries(variant, with_tools=True)):
                self.assertEqual(a["function"], b["function"])
                self.assertEqual(a["initial_config"], b["initial_config"])

    def test_exported_files_match_the_reviewed_overlay(self):
        for variant in VARIANTS:
            self.assertEqual(read_jsonl(PILOT_DIR / f"tasks_{variant}.jsonl"), build_entries(variant))

    def test_source_drift_and_missing_literals_are_rejected(self):
        source = json.loads((PILOT_DIR / "pilot.json").read_text(encoding="utf-8"))
        for mode in ["source_drift", "missing_literal"]:
            pilot = deepcopy(source)
            if mode == "source_drift":
                pilot["tasks"][0]["original_user_message"] = "Changed source text"
            else:
                pilot["tasks"][1]["variants"]["paraphrase"] = "Fill the tank."
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "pilot.json"
                path.write_text(json.dumps(pilot), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_pilot(path)

    def test_all_reference_trajectories_pass_official_scoring(self):
        gold = {entry["id"]: entry["ground_truth"] for entry in read_jsonl(
            PACKAGE_ROOT / "data/possible_answer/BFCL_v4_multi_turn_base.json"
        )}
        for variant in VARIANTS:
            for entry in build_entries(variant):
                with self.subTest(variant=variant, task=entry["id"]):
                    reference = gold[entry["id"]]
                    result = multi_turn_checker(
                        [[calls] for calls in reference], reference, deepcopy(entry),
                        "multi_turn_base", f"pilot_reference_{uuid4().hex}",
                    )
                    self.assertTrue(result["valid"], result)

    def test_default_cli_only_plans_without_credentials(self):
        from bfcl_eval.scripts.prompt_pilot import main
        output = io.StringIO()
        with patch.object(sys, "argv", ["prompt_pilot"]), redirect_stdout(output):
            with patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}):
                main()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["stage"], "plan")
        self.assertEqual(plan["complete_conversations"], 6)
        self.assertIn("result", plan["result_dir"])

    def test_inference_errors_are_not_scored_as_normal_model_failures(self):
        from bfcl_eval.scripts.prompt_pilot import validate_results
        with self.assertRaisesRegex(RuntimeError, "Inference/API error"):
            validate_results([{"id": "task", "result": "Error during inference: 401"}], ["task"])
        with self.assertRaisesRegex(ValueError, "Incomplete/duplicate"):
            validate_results([], ["task"])
        # A list that ends early remains a legitimate benchmark failure to score.
        validate_results([{"id": "task", "result": []}], ["task"])

    def test_generate_and_evaluate_entry_points_with_mock_http(self):
        from bfcl_eval import _llm_response_generation as generation
        from bfcl_eval.model_handler.api_inference.openrouter import OpenRouterHandler
        from bfcl_eval.scripts import prompt_pilot as runner

        gold = {entry["id"]: entry["ground_truth"] for entry in read_jsonl(
            PACKAGE_ROOT / "data/possible_answer/BFCL_v4_multi_turn_base.json"
        )}
        replies = []
        for entry in build_entries("information_order"):
            for calls in gold[entry["id"]]:
                tools = []
                for call in calls:
                    tree = ast.parse(call, mode="eval").body
                    self.assertEqual(tree.args, [])
                    tools.append({"id": f"call_{len(replies)}_{len(tools)}", "type": "function",
                                  "function": {"name": tree.func.id,
                                               "arguments": json.dumps({k.arg: ast.literal_eval(k.value)
                                                                        for k in tree.keywords})}})
                replies.extend([{"role": "assistant", "content": None, "tool_calls": tools},
                                {"role": "assistant", "content": "Done."}])
        expected_requests = len(replies)
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            message = replies.pop(0)
            return httpx.Response(200, json={
                "id": "offline-pilot", "object": "chat.completion", "created": 0,
                "model": "deepseek/deepseek-v3.2", "provider": "OfflineProvider",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            })

        def build_handler(model, temperature):
            handler = OpenRouterHandler("deepseek/deepseek-v3.2", temperature, model, True)
            handler.model_name_underline_replaced += "_" + uuid4().hex
            handler.client.close()
            handler.client = OpenAI(api_key="offline", base_url="https://pilot.test/v1", max_retries=0,
                                    http_client=httpx.Client(transport=httpx.MockTransport(respond)))
            self.addCleanup(handler.client.close)
            return handler

        model = "openrouter-deepseek-v3.2-FC"
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            args = ["prompt_pilot", "--variant", "information_order", "--models", model]
            with patch.dict("os.environ", {"OPENROUTER_API_KEY": "offline"}):
                with patch("dotenv.load_dotenv", return_value=False), \
                        patch.object(runner, "PILOT_DIR", base / "experiments/prompt_pilot"), \
                        patch.object(generation, "build_handler", side_effect=build_handler), \
                        redirect_stdout(io.StringIO()):
                    with patch.object(sys, "argv", args + ["--stage", "generate"]):
                        runner.main()
                    with patch.object(sys, "argv", args + ["--stage", "evaluate"]):
                        runner.main()
            self.assertEqual(len(requests), expected_requests)
            self.assertEqual(replies, [])
            scores = list((base / "score").rglob("*_score.json"))
            self.assertEqual(len(scores), 1)
            self.assertEqual(read_jsonl(scores[0])[0], {
                "accuracy": 1.0, "correct_count": 3, "total_count": 3,
            })

    def test_order_swap_can_preserve_final_state_but_change_intermediate_state(self):
        scenario = {"root": {"documents": {"type": "directory", "contents": {
            "notes.txt": {"type": "file", "content": "draft"},
            "archive": {"type": "directory", "contents": {}},
        }}}}
        edit_first, move_first = GorillaFileSystem(), GorillaFileSystem()
        edit_first._load_scenario(deepcopy(scenario))
        move_first._load_scenario(deepcopy(scenario))
        edit_first.echo(content="final", file_name="notes.txt")
        move_first.mv(source="notes.txt", destination="archive")
        self.assertNotEqual(edit_first.root, move_first.root)
        edit_first.mv(source="notes.txt", destination="archive")
        edit_first.cd(folder="archive")
        move_first.cd(folder="archive")
        move_first.echo(content="final", file_name="notes.txt")
        self.assertEqual(edit_first.root, move_first.root)
        self.assertEqual(edit_first.cat("notes.txt"), {"file_content": "final"})
        self.assertEqual(move_first.cat("notes.txt"), {"file_content": "final"})


if __name__ == "__main__":
    unittest.main()
