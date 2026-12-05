"""Offline HTTP contract and real BFCL multi-turn tests; no API key is needed."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from openai import OpenAI

from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.model_handler.api_inference.openrouter import (
    DEFAULT_PROVIDERS,
    EFFORT_REASONING_MODELS,
    OpenRouterHandler,
)


def completion(name=None, arguments=None, content="Done.", reasoning_details=None):
    message = {"role": "assistant", "content": content}
    if name:
        message["content"] = None
        message["tool_calls"] = [{
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]
    if reasoning_details is not None:
        message["reasoning_details"] = reasoning_details
    return {
        "id": "gen-offline-test", "object": "chat.completion", "created": 0,
        "model": "offline-model", "provider": "OfflineProvider",
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if name else "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                  "cost": 0.0001},
    }


class OpenRouterTests(unittest.TestCase):
    def setUp(self):
        clean_env = {key: value for key, value in os.environ.items()
                     if not key.startswith(("OPENROUTER_", "OPENAI_"))}
        clean_env["OPENROUTER_API_KEY"] = "offline-key"
        self.env = patch.dict(os.environ, clean_env, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def make_handler(self, model="openai/gpt-5.1"):
        handler = OpenRouterHandler(model, 0, "offline-FC", True)
        self.addCleanup(handler.client.close)
        return handler

    def mock_http(self, handler, responses):
        responses = iter(responses)
        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/api/v1/chat/completions")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=next(responses))

        handler.client.close()
        handler.client = OpenAI(
            api_key="offline-key", base_url="https://openrouter.test/api/v1",
            max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )
        self.addCleanup(handler.client.close)
        return requests

    def test_openrouter_credentials_are_independent(self):
        os.environ["OPENAI_API_KEY"] = "unrelated-key"
        os.environ["OPENAI_BASE_URL"] = "https://unrelated.test/v1"
        handler = self.make_handler()
        self.assertEqual(handler.client.api_key, "offline-key")
        self.assertEqual(str(handler.client.base_url), "https://openrouter.ai/api/v1/")
        self.assertEqual(handler.client.max_retries, 2)

    def test_missing_key_fails_without_using_openai_key(self):
        del os.environ["OPENROUTER_API_KEY"]
        os.environ["OPENAI_API_KEY"] = "unrelated-key"
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
            self.make_handler()

    def test_invalid_settings_fail_before_requests(self):
        for setting, value in [
            ("OPENROUTER_MAX_TOKENS", "0"),
            ("OPENROUTER_TIMEOUT", "nan"),
            ("OPENROUTER_REASONING_ENABLED", "yes"),
            ("OPENROUTER_REASONING_EFFORT", "none"),
            ("OPENROUTER_PROVIDERS", '["openai"]'),
            ("OPENROUTER_PROVIDERS", '{"openai/gpt-5.1": ""}'),
        ]:
            with self.subTest(setting=setting), patch.dict(os.environ, {setting: value}):
                with self.assertRaises(ValueError):
                    self.make_handler()

    def test_all_four_models_are_registered(self):
        from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
        from bfcl_eval.constants.supported_models import SUPPORTED_MODELS

        registered = {key: value for key, value in MODEL_CONFIG_MAPPING.items()
                      if value.model_handler is OpenRouterHandler}
        self.assertEqual(len(registered), 4)
        self.assertEqual(set(registered), {
            "openrouter-gpt-5.1-FC", "openrouter-claude-sonnet-5.5-FC",
            "openrouter-deepseek-v3.2-FC", "openrouter-glm-4.7-FC",
        })
        self.assertEqual({value.model_name for value in registered.values()},
                         set(DEFAULT_PROVIDERS))
        for key, value in registered.items():
            self.assertIn(key, SUPPORTED_MODELS)
            self.assertTrue(value.is_fc_model)

    def test_wire_request_for_each_model(self):
        for model, provider in DEFAULT_PROVIDERS.items():
            with self.subTest(model=model):
                handler = self.make_handler(model)
                requests = self.mock_http(handler, [completion()])
                data = {"message": [{"role": "user", "content": "Hello"}],
                        "tools": [{"type": "function", "function": {
                            "name": "lookup", "parameters": {"type": "object"}}}]}
                handler._query_FC(data)
                body = requests[0]
                self.assertEqual(body["model"], model)
                self.assertEqual(body["max_tokens"], 2048)
                self.assertEqual(body["tools"], data["tools"])
                self.assertNotIn("store", body)
                self.assertEqual(body["provider"], {
                    "only": [provider], "allow_fallbacks": False,
                    "require_parameters": True,
                })
                if model in EFFORT_REASONING_MODELS:
                    self.assertNotIn("temperature", body)
                    self.assertEqual(body["reasoning"], {"effort": "low"})
                else:
                    self.assertEqual(body["temperature"], 0)
                    self.assertEqual(body["reasoning"], {"enabled": False})
                log = data["inference_input_log"]["openrouter"]
                self.assertEqual(log["response_provider"], "OfflineProvider")
                self.assertEqual(log["cost_usd"], 0.0001)
                if model in EFFORT_REASONING_MODELS:
                    self.assertTrue(log["reasoning_enabled"])
                    self.assertEqual(log["reasoning_effort"], "low")
                    self.assertIsNone(log["temperature"])
                else:
                    self.assertFalse(log["reasoning_enabled"])
                    self.assertIsNone(log["reasoning_effort"])
                    self.assertEqual(log["temperature"], 0)
                self.assertNotIn("offline-key", json.dumps(data))

    def test_effort_models_keep_thinking_when_optional_thinking_is_disabled(self):
        os.environ["OPENROUTER_REASONING_EFFORT"] = "medium"
        os.environ["OPENROUTER_REASONING_ENABLED"] = "false"
        for model in EFFORT_REASONING_MODELS:
            with self.subTest(model=model):
                handler = self.make_handler(model)
                requests = self.mock_http(handler, [completion()])
                data = {"message": [], "tools": []}
                handler._query_FC(data)
                self.assertEqual(requests[0]["reasoning"], {"effort": "medium"})
                self.assertNotIn("temperature", requests[0])
                self.assertTrue(data["inference_input_log"]["openrouter"]["reasoning_enabled"])

    def test_reasoning_token_usage_is_logged(self):
        handler = self.make_handler()
        response = completion()
        response["usage"]["completion_tokens_details"] = {"reasoning_tokens": 6}
        self.mock_http(handler, [response])
        data = {"message": [], "tools": []}
        handler._query_FC(data)
        self.assertEqual(data["inference_input_log"]["openrouter"]["reasoning_tokens"], 6)

    def test_provider_reasoning_and_output_limit_overrides(self):
        os.environ.update({
            "OPENROUTER_PROVIDERS": '{"deepseek/deepseek-v3.2":"siliconflow"}',
            "OPENROUTER_REASONING_ENABLED": "true",
            "OPENROUTER_MAX_TOKENS": "4096",
        })
        handler = self.make_handler("deepseek/deepseek-v3.2")
        requests = self.mock_http(handler, [completion()])
        handler._query_FC({"message": [], "tools": []})
        self.assertEqual(requests[0]["provider"]["only"], ["siliconflow"])
        self.assertEqual(requests[0]["reasoning"], {"enabled": True})
        self.assertEqual(requests[0]["max_tokens"], 4096)

    def test_api_error_is_not_an_empty_successful_completion(self):
        handler = self.make_handler()
        self.mock_http(handler, [{"error": {"code": 503, "message": "Unavailable"}}])
        with self.assertRaisesRegex(RuntimeError, "no completion choices"):
            handler._query_FC({"message": [], "tools": []})

    def test_missing_usage_is_reported(self):
        handler = self.make_handler()
        response = completion()
        response["usage"] = None
        self.mock_http(handler, [response])
        result, _ = handler._query_FC({"message": [], "tools": []})
        with self.assertRaisesRegex(RuntimeError, "token usage"):
            handler._parse_query_response_FC(result)

    def test_text_only_native_responses_end_the_turn_without_decode_errors(self):
        handler = self.make_handler()
        for text in ["Task completed.", "", None, "touch(file_name='notes.txt')"]:
            with self.subTest(text=text):
                self.assertEqual(handler.decode_execute(text, False), [])

    def test_malformed_native_tool_arguments_are_not_treated_as_plain_text(self):
        handler = self.make_handler()
        with self.assertRaises(json.JSONDecodeError):
            handler.decode_execute([{"lookup": '{"id":'}], False)

    def test_multiple_tool_ids_and_response_only_fields(self):
        handler = self.make_handler()
        response = completion("lookup", {"id": 1})
        response["choices"][0]["message"]["tool_calls"].append({
            "id": "call_second", "type": "function",
            "function": {"name": "lookup", "arguments": '{"id": 2}'},
        })
        response["choices"][0]["message"]["annotations"] = [{"type": "test"}]
        self.mock_http(handler, [response])
        raw, _ = handler._query_FC({"message": [], "tools": []})
        parsed = handler._parse_query_response_FC(raw)
        data = {"message": []}
        handler._add_assistant_message_FC(data, parsed)
        handler._add_execution_results_FC(data, ["first", "second"], parsed)
        self.assertEqual([m["tool_call_id"] for m in data["message"][1:]],
                         ["call_lookup", "call_second"])
        self.assertNotIn("annotations", data["message"][0])

    def test_real_bfcl_multi_turn_execution_and_scoring_for_each_model(self):
        docs = Path(__file__).resolve().parents[1] / "bfcl_eval/data/multi_turn_func_doc/gorilla_file_system.json"
        functions = [json.loads(line) for line in docs.read_text(encoding="utf-8").splitlines()]
        functions = [f for f in functions if f["name"] in {"touch", "echo", "cat"}]
        signature = [{"type": "reasoning.encrypted", "data": "opaque-signature",
                      "signature": None, "index": 0}]

        for model in DEFAULT_PROVIDERS:
            with self.subTest(model=model):
                handler = self.make_handler(model)
                requests = self.mock_http(handler, [
                    completion("touch", {"file_name": "notes.txt"}, reasoning_details=signature),
                    completion("echo", {"content": "hello", "file_name": "notes.txt"}),
                    completion(),
                    completion("cat", {"file_name": "notes.txt"}),
                    completion(content="hello"),
                ])
                entry = {
                    "id": f"multi_turn_base_{uuid4().int}",
                    "question": [[{"role": "user", "content": "Create notes.txt containing hello."}],
                                 [{"role": "user", "content": "Read that file."}]],
                    "initial_config": {"GorillaFileSystem": {
                        "root": {"workspace": {"type": "directory", "contents": {}}}}},
                    "involved_classes": ["GorillaFileSystem"],
                    "function": deepcopy(functions),
                }
                with redirect_stdout(io.StringIO()):
                    responses, metadata = handler.inference(entry, True, False)
                self.assertEqual(len(requests), 5)
                self.assertTrue(all(request["tools"] for request in requests))
                self.assertEqual(requests[1]["messages"][1]["reasoning_details"], signature)
                self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "call_touch")
                self.assertEqual(requests[3]["messages"][-1]["content"], "Read that file.")
                self.assertEqual(json.loads(requests[4]["messages"][-1]["content"]),
                                 {"file_content": "hello"})
                self.assertEqual(metadata["input_token_count"], [[100, 100, 100], [100, 100]])
                decode_errors = [event for turn in metadata["inference_log"]
                                 if isinstance(turn, dict)
                                 for step, events in turn.items() if step.startswith("step_")
                                 for event in events
                                 if event.get("role") == "handler_log" and "error" in event]
                self.assertEqual(decode_errors, [])
                decoded = [[handler.decode_execute(step, False) for step in turn]
                           for turn in responses]
                gold = [["touch(file_name='notes.txt')",
                         "echo(content='hello',file_name='notes.txt')"],
                        ["cat(file_name='notes.txt')"]]
                result = multi_turn_checker(decoded, gold, entry, "multi_turn_base",
                                            handler.model_name_underline_replaced)
                self.assertTrue(result["valid"], result)


if __name__ == "__main__":
    unittest.main()
