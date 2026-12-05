"""OpenRouter Chat Completions adapter for native BFCL tool calling."""

import json
import math
import os
import time
from copy import deepcopy

from bfcl_eval.model_handler.api_inference.openai_completion import (
    OpenAICompletionsHandler,
)


# Pin a provider as well as a model so paraphrases use the same serving backend.
DEFAULT_PROVIDERS = {
    "openai/gpt-5.1": "openai",
    "anthropic/claude-sonnet-5.5": "anthropic",
    "deepseek/deepseek-v3.2": "deepinfra/fp4",
    "z-ai/glm-4.7": "deepinfra/fp4",
}
EFFORT_REASONING_MODELS = {"openai/gpt-5.1", "anthropic/claude-sonnet-5.5"}
OPTIONAL_REASONING_MODELS = {"deepseek/deepseek-v3.2", "z-ai/glm-4.7"}


class OpenRouterHandler(OpenAICompletionsHandler):
    def __init__(self, model_name, temperature, registry_name, is_fc_model, **kwargs):
        self.max_tokens = int(os.getenv("OPENROUTER_MAX_TOKENS") or "2048")
        if self.max_tokens <= 0:
            raise ValueError("OPENROUTER_MAX_TOKENS must be a positive integer.")

        reasoning = (os.getenv("OPENROUTER_REASONING_ENABLED") or "false").lower()
        if reasoning not in {"true", "false"}:
            raise ValueError("OPENROUTER_REASONING_ENABLED must be true or false.")
        self.reasoning_enabled = reasoning == "true"

        self.reasoning_effort = (
            os.getenv("OPENROUTER_REASONING_EFFORT") or "low"
        ).strip().lower()
        if self.reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("OPENROUTER_REASONING_EFFORT must be low, medium, or high.")

        providers = json.loads(os.getenv("OPENROUTER_PROVIDERS") or "{}")
        if not isinstance(providers, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) or not value.strip()
            for key, value in providers.items()
        ):
            raise ValueError("OPENROUTER_PROVIDERS must map model IDs to provider slugs.")
        provider = providers.get(model_name, DEFAULT_PROVIDERS.get(model_name))
        if provider is None:
            raise ValueError(f"Set OPENROUTER_PROVIDERS for model {model_name!r}.")
        self.provider = provider

        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)

    def decode_execute(self, result, has_tool_call_tag):
        # Native FC responses without tool_calls are returned by the parent
        # parser as text (or None). That is the normal end of a user turn,
        # not a malformed tool call. Keep the text in the result/history.
        if self.is_fc_model and (result is None or isinstance(result, str)):
            return []
        return super().decode_execute(result, has_tool_call_tag)

    def _build_client_kwargs(self):
        # Deliberately independent of OPENAI_API_KEY / OPENAI_BASE_URL.
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in the BFCL project .env file.")
        timeout = float(os.getenv("OPENROUTER_TIMEOUT") or "120")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("OPENROUTER_TIMEOUT must be a positive finite number.")
        return {
            "api_key": api_key,
            "base_url": os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1",
            "timeout": timeout,
            # SDK retries are bounded; do not inherit the unbounded rate-limit loop.
            "max_retries": 2,
        }

    def generate_with_backoff(self, **kwargs):
        # `store` is OpenAI-specific and is not advertised by these endpoints.
        kwargs.pop("store", None)
        kwargs["max_tokens"] = self.max_tokens
        extra_body = deepcopy(kwargs.get("extra_body") or {})
        extra_body["provider"] = {
            "only": [self.provider],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        if self.model_name in EFFORT_REASONING_MODELS:
            # Sonnet 5.5 requires thinking; GPT-5.1 sampling parameters are not
            # supported in this reasoning mode. Do not send temperature to either.
            kwargs.pop("temperature", None)
            extra_body["reasoning"] = {"effort": self.reasoning_effort}
        elif self.model_name in OPTIONAL_REASONING_MODELS:
            extra_body["reasoning"] = {"enabled": self.reasoning_enabled}
        kwargs["extra_body"] = extra_body

        start = time.monotonic()
        response = self.client.chat.completions.create(**kwargs)
        latency = time.monotonic() - start
        if not getattr(response, "choices", None):
            raise RuntimeError(
                "OpenRouter returned no completion choices. Check the provider/API "
                "error before treating this request as a benchmark result."
            )
        return response, latency

    def _query_FC(self, inference_data):
        response, latency = super()._query_FC(inference_data)
        # Saved by BFCL when --include-input-log is enabled. No credentials here.
        inference_data["inference_input_log"]["openrouter"] = {
            "requested_model": self.model_name,
            "requested_provider": self.provider,
            "response_model": response.model,
            "response_provider": getattr(response, "provider", None),
            "generation_id": response.id,
            "cost_usd": getattr(response.usage, "cost", None),
            "max_tokens": self.max_tokens,
            "reasoning_enabled": (
                True if self.model_name in EFFORT_REASONING_MODELS
                else self.reasoning_enabled
            ),
            "reasoning_effort": (
                self.reasoning_effort if self.model_name in EFFORT_REASONING_MODELS else None
            ),
            "reasoning_tokens": getattr(
                getattr(response.usage, "completion_tokens_details", None),
                "reasoning_tokens", None,
            ),
            "temperature": (
                None if self.model_name in EFFORT_REASONING_MODELS else self.temperature
            ),
            "finish_reason": response.choices[0].finish_reason,
        }
        return response, latency

    def _parse_query_response_FC(self, api_response):
        if api_response.usage is None:
            raise RuntimeError("OpenRouter response is missing token usage metadata.")
        response_data = super()._parse_query_response_FC(api_response)
        message = api_response.choices[0].message
        # Filter response-only fields while preserving reasoning/signatures exactly.
        # Recursive exclude_none would modify nested reasoning_details blocks.
        raw_message = message.model_dump()
        response_data["model_responses_message_for_chat_history"] = {
            key: raw_message[key]
            for key in (
                "role", "content", "tool_calls", "reasoning", "reasoning_details",
                "reasoning_content",
            )
            if key in raw_message and raw_message[key] is not None
        }
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )
        if reasoning:
            response_data["reasoning_content"] = reasoning
        return response_data
