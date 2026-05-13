"""
title: DeepSeek V4 Pipe - Reasoning + Native Tools
author: Shallow Dream
version: 0.2.2
license: MIT
requirements: aiohttp, pydantic>=2.0.0
required_open_webui_version: 0.9.2
environment_variables:
  - DEEPSEEK_API_KEY (optional; can also be set in Valves)

Open WebUI pipe for DeepSeek V4 OpenAI-compatible Chat Completions.

Fixes in 0.2.2:
- Recovers reasoning_content for thinking + tool-call loops even when OpenWebUI
  stores reasoning as a separate assistant display message.
- Remembers streamed reasoning_content by tool_call_id inside the Pipe instance and
  restores it on the follow-up request after the native tool result.
- Drops invalid empty assistant messages before sending to DeepSeek.
- Removes OpenWebUI display-only reasoning/tool-call details from assistant content.
- Drops orphan tool messages without a matching tool_call_id.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Tuple, Union

import aiohttp
from pydantic import BaseModel, Field

try:
    from open_webui.utils.misc import convert_output_to_messages, pop_system_message
except Exception:  # pragma: no cover
    convert_output_to_messages = None

    def pop_system_message(messages: List[dict]) -> Tuple[Optional[dict], List[dict]]:
        for idx, message in enumerate(messages or []):
            if message.get("role") == "system":
                return message, messages[:idx] + messages[idx + 1 :]
        return None, messages or []


class Pipe:
    REASONING_TAG_RE = re.compile(
        r"<(?:think|thinking|reason|reasoning|thought|Thought)>\s*(.*?)\s*</(?:think|thinking|reason|reasoning|thought|Thought)>",
        re.S,
    )
    REASONING_DETAILS_RE = re.compile(
        r"<details\b[^>]*type=[\"']reasoning[\"'][^>]*>\s*<summary>.*?</summary>\s*(.*?)\s*</details>",
        re.S | re.I,
    )
    TOOL_DETAILS_RE = re.compile(
        r"<details\b[^>]*type=[\"']tool_calls[\"'][^>]*>.*?</details>",
        re.S | re.I,
    )

    MODEL_ALIASES = {
        "v4-flash": {"api_model": "deepseek-v4-flash", "name": "V4 Flash"},
        "v4-pro": {"api_model": "deepseek-v4-pro", "name": "V4 Pro"},
        "deepseek-v4-flash": {"api_model": "deepseek-v4-flash", "name": "V4 Flash"},
        "deepseek-v4-pro": {"api_model": "deepseek-v4-pro", "name": "V4 Pro"},
    }
    PIPE_MODEL_IDS = ["v4-flash", "v4-pro"]

    CONTEXT_LENGTH = 1_000_000
    MAX_USAGE_BUCKETS = 256
    MAX_REASONING_BUCKETS = 512

    class Valves(BaseModel):
        DEEPSEEK_API_KEY: str = Field(default="", description="DeepSeek API key")
        API_BASE_URL: str = Field(
            default="https://api.deepseek.com",
            description="DeepSeek OpenAI-compatible base URL",
        )
        ENABLE_REASONING: bool = Field(
            default=True,
            description="Preserve reasoning_content for thinking+tool loops",
        )
        SHOW_REASONING: bool = Field(
            default=True,
            description="Stream reasoning_content as structured thinking deltas",
        )
        ENABLE_TOOLS: bool = Field(
            default=True,
            description="Forward Open WebUI native tools/tool_choice",
        )
        INCLUDE_STREAM_USAGE: bool = Field(
            default=True,
            description="Request usage chunks and surface cache hit/miss tokens",
        )
        REQUEST_TIMEOUT: int = Field(default=180, ge=10, le=600)
        MAX_OUTPUT_TOKENS: int = Field(default=8192, ge=1, le=64000)
        TEMPERATURE: float = Field(
            default=-1.0,
            description="Default temperature for non-thinking mode; below 0 omits it",
        )
        DEBUG_DUMP_MESSAGES: bool = Field(
            default=False,
            description="Dump incoming and normalized messages for debugging",
        )
        DEBUG_DUMP_PATH: str = Field(
            default="/tmp/deepseek_pipe_debug.jsonl",
            description="Debug dump path inside OpenWebUI container",
        )

    class UserValves(BaseModel):
        THINKING_ENABLED: bool = Field(
            default=True,
            description="Enable DeepSeek thinking mode for this user",
        )
        REASONING_EFFORT: Literal["high", "max"] = Field(
            default="high",
            description="Thinking strength",
        )
        SHOW_REASONING: bool = Field(
            default=True,
            description="Stream reasoning_content as structured thinking deltas",
        )

    def __init__(self) -> None:
        logging.basicConfig(level=logging.INFO)
        self.type = "manifold"
        self.id = "deepseek"
        self.name = "DeepSeek"
        self.valves = self.Valves()
        self._usage_by_message_id: OrderedDict[str, dict] = OrderedDict()
        self._reasoning_by_tool_call_id: OrderedDict[str, str] = OrderedDict()

    def pipes(self) -> List[dict]:
        return [
            {
                "id": model_id,
                "name": self.MODEL_ALIASES[model_id]["name"],
                "context_length": self.CONTEXT_LENGTH,
            }
            for model_id in self.PIPE_MODEL_IDS
        ]

    def _api_key(self) -> str:
        return (
            self.valves.DEEPSEEK_API_KEY or os.getenv("DEEPSEEK_API_KEY") or ""
        ).strip()

    def _model_key(self, raw_model: str) -> str:
        model = str(raw_model or "v4-flash").strip()
        for sep in ("/", ":", "."):
            if sep in model:
                model = model.split(sep)[-1]
        return model.lower()

    def _model_spec(self, raw_model: str) -> dict:
        return self.MODEL_ALIASES.get(
            self._model_key(raw_model),
            self.MODEL_ALIASES["v4-flash"],
        )

    def _content_to_text(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    if part.get("type") in {"text", "input_text"} and isinstance(
                        part.get("text"), str
                    ):
                        parts.append(part["text"])
                    elif isinstance(part.get("text"), str):
                        parts.append(part["text"])
                    elif part.get("type") == "tool_result":
                        parts.append(self._content_to_text(part.get("content")))
            return "\n".join(p for p in parts if p)
        return str(content)

    def _contains_unsupported_media(self, value: Any) -> bool:
        if isinstance(value, list):
            return any(self._contains_unsupported_media(item) for item in value)
        if isinstance(value, dict):
            part_type = value.get("type")
            if part_type in {
                "image",
                "image_url",
                "input_image",
                "document",
                "input_file",
                "file",
            }:
                return True
            if any(key in value for key in ("image_url", "image", "document", "file")):
                return True
            return any(self._contains_unsupported_media(v) for v in value.values())
        return False

    def _normalize_tool_calls(self, tool_calls: Any) -> Optional[List[dict]]:
        if not isinstance(tool_calls, list) or not tool_calls:
            return None

        normalized: List[dict] = []
        for index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue

            function = call.get("function") or {}
            if not isinstance(function, dict):
                continue

            name = function.get("name")
            if not name:
                continue

            arguments = function.get("arguments", "{}")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)

            normalized.append(
                {
                    "id": call.get("id") or f"call_{index}_{int(time.time() * 1000)}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )

        return normalized or None

    def _tool_call_ids(self, tool_calls: Any) -> List[str]:
        if not isinstance(tool_calls, list):
            return []
        ids: List[str] = []
        for call in tool_calls:
            if isinstance(call, dict) and call.get("id"):
                ids.append(str(call["id"]))
        return ids

    def _remember_reasoning_for_tool_calls(
        self, tool_calls: Any, reasoning: Optional[str]
    ) -> None:
        if not reasoning or not self.valves.ENABLE_REASONING:
            return

        reasoning = str(reasoning).strip()
        if not reasoning:
            return

        for call_id in self._tool_call_ids(tool_calls):
            self._reasoning_by_tool_call_id[call_id] = reasoning
            self._reasoning_by_tool_call_id.move_to_end(call_id)

        while len(self._reasoning_by_tool_call_id) > self.MAX_REASONING_BUCKETS:
            self._reasoning_by_tool_call_id.popitem(last=False)

    def _reasoning_for_tool_calls(self, tool_calls: Any) -> Optional[str]:
        for call_id in self._tool_call_ids(tool_calls):
            reasoning = self._reasoning_by_tool_call_id.get(call_id)
            if reasoning:
                self._reasoning_by_tool_call_id.move_to_end(call_id)
                return reasoning
        return None

    def _convert_output_to_messages(self, output: Any) -> List[dict]:
        if not isinstance(output, list) or convert_output_to_messages is None:
            return []
        converted = convert_output_to_messages(output, raw=True)
        return converted if isinstance(converted, list) else []

    def _expand_openwebui_output_messages(self, messages: List[dict]) -> List[dict]:
        expanded: List[dict] = []
        for message in messages or []:
            if not isinstance(message, dict):
                continue

            converted = self._convert_output_to_messages(message.get("output"))
            if message.get("role") == "assistant" and converted:
                expanded.extend(converted)
                continue

            clean_message = {
                key: value for key, value in message.items() if key != "output"
            }
            expanded.append(clean_message)

        return expanded

    def _extract_reasoning_from_content(
        self, content: str
    ) -> tuple[str, Optional[str]]:
        if not isinstance(content, str) or not content:
            return content or "", None

        reasoning_parts: List[str] = []

        def collect_tag(match: re.Match) -> str:
            value = match.group(1).strip()
            if value:
                reasoning_parts.append(value)
            return ""

        source = content
        if any(
            marker in source
            for marker in ("&lt;think", "&lt;thinking", "&lt;reason", "&lt;details")
        ):
            source = html.unescape(source)

        cleaned = self.REASONING_TAG_RE.sub(collect_tag, source)

        def collect_details(match: re.Match) -> str:
            value = match.group(1)
            value = re.sub(r"<[^>]+>", "", value)
            value = html.unescape(value).strip()
            value = "\n".join(
                line[2:] if line.startswith("> ") else line
                for line in value.splitlines()
            )
            if value:
                reasoning_parts.append(value)
            return ""

        cleaned = self.REASONING_DETAILS_RE.sub(collect_details, cleaned)
        cleaned = self.TOOL_DETAILS_RE.sub("", cleaned).strip()

        reasoning = "\n".join(part for part in reasoning_parts if part).strip() or None
        return cleaned, reasoning

    def _has_non_empty_content(self, value: Any) -> bool:
        return isinstance(value, str) and value.strip() != ""

    def _next_assistant_has_tool_calls(self, messages: List[dict], index: int) -> bool:
        for next_message in messages[index + 1 :]:
            if not isinstance(next_message, dict):
                continue
            role = next_message.get("role")
            if role != "assistant":
                return False
            return bool(self._normalize_tool_calls(next_message.get("tool_calls")))
        return False

    def _normalize_messages(self, messages: List[dict]) -> List[dict]:
        expanded_messages = self._expand_openwebui_output_messages(messages or [])
        system_message, rest = pop_system_message(expanded_messages)

        normalized: List[dict] = []
        pending_reasoning_for_next_tool_call: Optional[str] = None

        if system_message:
            system_text = self._content_to_text(system_message.get("content")).strip()
            if system_text:
                normalized.append({"role": "system", "content": system_text})

        for index, message in enumerate(rest):
            if not isinstance(message, dict):
                continue

            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue

            if role == "system":
                content = self._content_to_text(message.get("content")).strip()
                if content:
                    normalized.append({"role": "system", "content": content})
                continue

            if role == "user":
                normalized.append(
                    {
                        "role": "user",
                        "content": self._content_to_text(message.get("content")),
                    }
                )
                continue

            if role == "tool":
                tool_call_id = message.get("tool_call_id") or message.get("id")
                if not tool_call_id:
                    continue

                normalized.append(
                    {
                        "role": "tool",
                        "content": self._content_to_text(message.get("content")),
                        "tool_call_id": str(tool_call_id),
                    }
                )
                continue

            tool_calls = self._normalize_tool_calls(message.get("tool_calls"))
            content = self._content_to_text(message.get("content"))
            content, tagged_reasoning = self._extract_reasoning_from_content(content)

            explicit_reasoning = message.get("reasoning_content")
            memory_reasoning = self._reasoning_for_tool_calls(tool_calls)
            reasoning = (
                explicit_reasoning
                or tagged_reasoning
                or pending_reasoning_for_next_tool_call
                or memory_reasoning
            )

            prefix = message.get("prefix") is True

            # OpenWebUI may serialize streamed reasoning_content as a plain
            # assistant message immediately before the assistant tool_calls message.
            # DeepSeek V4 does not want this as normal assistant content; it wants it
            # attached to the tool-call assistant as reasoning_content.
            if (
                not tool_calls
                and self._has_non_empty_content(content)
                and self._next_assistant_has_tool_calls(rest, index)
                and not prefix
            ):
                pending_reasoning_for_next_tool_call = reasoning or content
                continue

            if not tool_calls and not self._has_non_empty_content(content):
                if reasoning:
                    pending_reasoning_for_next_tool_call = reasoning
                continue

            assistant_message: Dict[str, Any] = {"role": "assistant"}

            if tool_calls:
                assistant_message["content"] = content if content else None
                assistant_message["tool_calls"] = tool_calls
                if reasoning and self.valves.ENABLE_REASONING:
                    assistant_message["reasoning_content"] = reasoning
                    self._remember_reasoning_for_tool_calls(tool_calls, reasoning)
                pending_reasoning_for_next_tool_call = None
            else:
                assistant_message["content"] = content
                if reasoning and self.valves.ENABLE_REASONING:
                    assistant_message["reasoning_content"] = reasoning

            if prefix:
                assistant_message["prefix"] = True

            normalized.append(assistant_message)

        return normalized

    def _sanitize_messages_for_deepseek(self, messages: List[dict]) -> List[dict]:
        sanitized: List[dict] = []
        pending_tool_call_ids: set[str] = set()

        for message in messages or []:
            if not isinstance(message, dict):
                continue

            role = message.get("role")

            if role == "assistant":
                message = dict(message)
                tool_calls = message.get("tool_calls")
                has_tool_calls = isinstance(tool_calls, list) and bool(tool_calls)
                has_content = self._has_non_empty_content(message.get("content"))

                if has_tool_calls and self.valves.ENABLE_REASONING:
                    if not message.get("reasoning_content"):
                        recovered = self._reasoning_for_tool_calls(tool_calls)
                        if recovered:
                            message["reasoning_content"] = recovered
                    if message.get("reasoning_content"):
                        self._remember_reasoning_for_tool_calls(
                            tool_calls, message.get("reasoning_content")
                        )

                if not has_tool_calls and not has_content:
                    continue

                sanitized.append(message)

                if has_tool_calls:
                    for call_id in self._tool_call_ids(tool_calls):
                        pending_tool_call_ids.add(call_id)

                continue

            if role == "tool":
                tool_call_id = message.get("tool_call_id")
                if not tool_call_id:
                    continue

                tool_call_id = str(tool_call_id)
                if tool_call_id not in pending_tool_call_ids:
                    continue

                sanitized.append(message)
                pending_tool_call_ids.discard(tool_call_id)
                continue

            if role in {"system", "user"}:
                sanitized.append(message)

        return sanitized

    def _normalize_tools(self, tools: Any) -> Optional[List[dict]]:
        if not self.valves.ENABLE_TOOLS or not isinstance(tools, list):
            return None

        normalized: List[dict] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue

            if tool.get("type") == "function" and isinstance(
                tool.get("function"), dict
            ):
                copied = json.loads(json.dumps(tool))
                if copied.get("function", {}).get("name"):
                    normalized.append(copied)
                continue

            if tool.get("name"):
                function = {
                    "name": tool.get("name"),
                    "description": tool.get("description", ""),
                    "parameters": tool.get(
                        "parameters",
                        {"type": "object", "properties": {}},
                    ),
                }
                normalized.append({"type": "function", "function": function})

        return normalized or None

    def _needs_beta(self, payload: dict) -> bool:
        messages = payload.get("messages") or []
        return bool(
            messages
            and isinstance(messages[-1], dict)
            and messages[-1].get("prefix") is True
        )

    def _api_url(self, beta: bool) -> str:
        base = self.valves.API_BASE_URL.rstrip("/")
        if beta and not base.endswith("/beta"):
            base += "/beta"
        return base + "/chat/completions"

    def _get_user_valve(self, __user__: Any, name: str, fallback: Any) -> Any:
        try:
            valves = (
                (__user__ or {}).get("valves")
                if isinstance(__user__, dict)
                else getattr(__user__, "valves", None)
            )
            if valves is None:
                return fallback
            if isinstance(valves, dict):
                return valves.get(name, fallback)
            return getattr(valves, name, fallback)
        except Exception:
            return fallback

    def _thinking_options(self, __user__: Any = None) -> tuple[bool, str, bool]:
        enabled = bool(self._get_user_valve(__user__, "THINKING_ENABLED", True))
        effort_raw = str(
            self._get_user_valve(__user__, "REASONING_EFFORT", "high") or "high"
        ).lower()
        effort = "max" if effort_raw in {"max", "xhigh", "maximum"} else "high"
        show = bool(
            self._get_user_valve(__user__, "SHOW_REASONING", self.valves.SHOW_REASONING)
        )
        return enabled, effort, show

    def _debug_dump(self, stage: str, data: Any) -> None:
        if not self.valves.DEBUG_DUMP_MESSAGES:
            return
        try:
            record = {"ts": time.time(), "stage": stage, "data": data}
            with open(self.valves.DEBUG_DUMP_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "DeepSeek pipe debug dump failed: %s", exc
            )

    def _build_payload(
        self,
        body: Dict[str, Any],
        stream: bool,
        __user__: Any = None,
    ) -> Dict[str, Any]:
        spec = self._model_spec(body.get("model", "v4-flash"))
        thinking_enabled, user_effort, _ = self._thinking_options(__user__)
        thinking_type = "enabled" if thinking_enabled else "disabled"

        reasoning_effort = body.get("reasoning_effort") or user_effort
        effort = str(reasoning_effort).lower()
        reasoning_effort = "max" if effort in {"max", "xhigh", "maximum"} else "high"

        raw_messages = body.get("messages", [])
        normalized_messages = self._sanitize_messages_for_deepseek(
            self._normalize_messages(raw_messages)
        )

        self._debug_dump(
            "messages",
            {"raw": raw_messages, "normalized": normalized_messages},
        )

        payload: Dict[str, Any] = {
            "model": spec["api_model"],
            "messages": normalized_messages,
            "stream": stream,
            "max_tokens": int(body.get("max_tokens") or self.valves.MAX_OUTPUT_TOKENS),
            "thinking": {"type": thinking_type},
        }

        if thinking_enabled:
            payload["reasoning_effort"] = reasoning_effort

        if thinking_type != "enabled":
            temperature = body.get("temperature", self.valves.TEMPERATURE)
            if temperature is not None and float(temperature) >= 0:
                payload["temperature"] = float(temperature)
            if body.get("top_p") is not None:
                payload["top_p"] = float(body["top_p"])
            if body.get("presence_penalty") is not None:
                payload["presence_penalty"] = float(body["presence_penalty"])
            if body.get("frequency_penalty") is not None:
                payload["frequency_penalty"] = float(body["frequency_penalty"])

        for key in ("stop", "response_format", "logprobs", "top_logprobs"):
            if body.get(key) is not None:
                payload[key] = body[key]

        tools = self._normalize_tools(body.get("tools"))
        if tools:
            payload["tools"] = tools
            if body.get("tool_choice") is not None:
                payload["tool_choice"] = body["tool_choice"]

        if stream and self.valves.INCLUDE_STREAM_USAGE:
            payload["stream_options"] = {"include_usage": True}

        self._debug_dump("payload", payload)
        return payload

    async def _post_json(self, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
        }

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.valves.REQUEST_TIMEOUT)
        ) as session:
            async with session.post(
                self._api_url(self._needs_beta(payload)),
                headers=headers,
                json=payload,
            ) as response:
                text = await response.text()
                if response.status >= 400:
                    raise RuntimeError(
                        f"DeepSeek API HTTP {response.status}: {text[:2000]}"
                    )
                return json.loads(text)

    def _new_usage_bucket(self) -> dict:
        return {"_deepseek_api_calls": 0}

    def _merge_usage(self, target: dict, usage: dict) -> dict:
        for key, value in usage.items():
            if isinstance(value, bool):
                target[key] = value
            elif isinstance(value, (int, float)):
                target[key] = target.get(key, 0) + value
            elif isinstance(value, dict):
                existing = target.get(key)
                if not isinstance(existing, dict):
                    existing = {}
                    target[key] = existing
                self._merge_usage(existing, value)
            else:
                target[key] = value
        return target

    def _usage_for_openwebui_metrics(self, usage: dict) -> dict:
        metrics = json.loads(json.dumps(usage))
        prompt_tokens = metrics.pop("prompt_tokens", None)
        completion_tokens = metrics.pop("completion_tokens", None)

        if prompt_tokens is not None:
            metrics["input_tokens"] = prompt_tokens
        if completion_tokens is not None:
            metrics["output_tokens"] = completion_tokens
        if (
            metrics.get("total_tokens") is None
            and prompt_tokens is not None
            and completion_tokens is not None
        ):
            metrics["total_tokens"] = int(prompt_tokens) + int(completion_tokens)

        return metrics

    def _record_usage(self, usage_key: str, usage: Any) -> Optional[dict]:
        if not isinstance(usage, dict) or not usage:
            return None

        key = usage_key or "__default__"
        bucket = self._usage_by_message_id.setdefault(key, self._new_usage_bucket())
        self._usage_by_message_id.move_to_end(key)

        while len(self._usage_by_message_id) > self.MAX_USAGE_BUCKETS:
            self._usage_by_message_id.popitem(last=False)

        bucket["_deepseek_api_calls"] = int(bucket.get("_deepseek_api_calls", 0)) + 1
        self._merge_usage(bucket, usage)
        return self._usage_for_openwebui_metrics(bucket)

    def _reset_usage_if_new_user_turn(self, usage_key: str, messages: Any) -> None:
        if not isinstance(messages, list) or not messages:
            return

        last_message = next(
            (message for message in reversed(messages) if isinstance(message, dict)),
            None,
        )

        if last_message and last_message.get("role") == "user":
            self._usage_by_message_id[usage_key or "__default__"] = (
                self._new_usage_bucket()
            )

    async def _stream(
        self,
        payload: dict,
        __user__: Any = None,
        usage_key: str = "",
    ) -> AsyncIterator[Union[str, dict]]:
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
        }

        url = self._api_url(self._needs_beta(payload))
        model = payload.get("model", "deepseek-v4-flash")
        completion_id = f"chatcmpl-deepseek-{int(time.time() * 1000)}"

        _, _, show_reasoning = self._thinking_options(__user__)
        buffer = ""
        reasoning_parts: List[str] = []
        tool_states: Dict[int, dict] = {}

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.valves.REQUEST_TIMEOUT)
        ) as session:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status >= 400:
                    text = await response.text()
                    yield {
                        "error": {
                            "message": f"DeepSeek API error {response.status}: {text[:2000]}",
                            "type": "api_error",
                        }
                    }
                    return

                async for raw in response.content.iter_any():
                    buffer += raw.decode("utf-8", errors="ignore")

                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()

                        if not line or not line.startswith("data:"):
                            continue

                        data_text = line[5:].strip()
                        if data_text == "[DONE]":
                            final_reasoning = "".join(reasoning_parts).strip()
                            self._remember_reasoning_for_tool_calls(
                                list(tool_states.values()), final_reasoning
                            )
                            return

                        try:
                            event = json.loads(data_text)
                        except json.JSONDecodeError:
                            continue

                        usage = (
                            self._record_usage(usage_key, event.get("usage"))
                            if event.get("usage")
                            else None
                        )

                        if usage and not event.get("choices"):
                            yield {
                                "id": event.get("id") or completion_id,
                                "object": "chat.completion.chunk",
                                "created": event.get("created") or int(time.time()),
                                "model": event.get("model") or model,
                                "choices": [],
                                "usage": usage,
                            }
                            continue

                        choice = (event.get("choices") or [{}])[0]
                        delta = choice.get("delta") or {}
                        finish_reason = choice.get("finish_reason")

                        out_delta: Dict[str, Any] = {}

                        reasoning = delta.get("reasoning_content")
                        if reasoning:
                            reasoning_parts.append(reasoning)
                            if show_reasoning:
                                out_delta["reasoning_content"] = reasoning

                        content = delta.get("content")
                        if content:
                            out_delta["content"] = content

                        tool_calls = delta.get("tool_calls")
                        if isinstance(tool_calls, list) and tool_calls:
                            out_tool_deltas = []
                            for call in tool_calls:
                                if not isinstance(call, dict):
                                    continue

                                index = int(call.get("index", 0))
                                state = tool_states.setdefault(
                                    index,
                                    {
                                        "index": index,
                                        "id": call.get("id")
                                        or f"call_{index}_{int(time.time() * 1000)}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )

                                if call.get("id"):
                                    state["id"] = call["id"]
                                if call.get("type"):
                                    state["type"] = call["type"]

                                function = call.get("function") or {}
                                if isinstance(function, dict):
                                    if function.get("name"):
                                        state["function"]["name"] += function["name"]
                                    if function.get("arguments"):
                                        state["function"]["arguments"] += function[
                                            "arguments"
                                        ]

                                out_tool_deltas.append(call)

                            final_reasoning = "".join(reasoning_parts).strip()
                            self._remember_reasoning_for_tool_calls(
                                list(tool_states.values()), final_reasoning
                            )
                            if out_tool_deltas:
                                out_delta["tool_calls"] = out_tool_deltas

                        if out_delta or finish_reason:
                            chunk = {
                                "id": event.get("id") or completion_id,
                                "object": "chat.completion.chunk",
                                "created": event.get("created") or int(time.time()),
                                "model": event.get("model") or model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": out_delta,
                                        "finish_reason": finish_reason,
                                    }
                                ],
                            }

                            if usage:
                                chunk["usage"] = usage

                            yield chunk

    async def pipe(
        self,
        body: Dict[str, Any],
        __event_emitter__=None,
        __user__=None,
        __metadata__=None,
    ) -> Union[str, AsyncIterator[Union[str, dict]]]:
        metadata = __metadata__ or body.get("metadata") or {}
        usage_key = "__default__"

        if isinstance(metadata, dict):
            usage_key = str(
                metadata.get("message_id") or metadata.get("chat_id") or "__default__"
            )

        self._reset_usage_if_new_user_turn(usage_key, body.get("messages", []))

        if not self._api_key():
            return "DeepSeek API key is missing. Set DEEPSEEK_API_KEY in this pipe's Valves or environment."

        if self._contains_unsupported_media(
            body.get("messages", [])
        ) or self._contains_unsupported_media(body.get("files", [])):
            return "DeepSeek V4 does not support image/document input through this pipe. Please send text-only content."

        stream = bool(body.get("stream", True))
        payload = self._build_payload(body, stream=stream, __user__=__user__)

        if stream:
            return self._stream(payload, __user__=__user__, usage_key=usage_key)

        try:
            return await self._post_json(payload)
        except Exception as exc:
            return f"DeepSeek API error: {exc}"
