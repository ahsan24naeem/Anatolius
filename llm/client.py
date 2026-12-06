"""Unified LLM client supporting Groq, Ollama, and deterministic Fake backends.

Features:
- Single chat(messages, tools=None, temperature=0) interface returning:
  {"text": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}], "latency_ms": int}
- SQLite disk cache keyed by (backend, model, messages, tools, temperature, seed)
- Exponential backoff with jitter on HTTP 429 / 5xx and transient network errors
- Thread-safe requests-per-minute (RPM) limiter
- Global call counter with hard MAX_LLM_CALLS budget cap per campaign
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from config import Settings, get_settings


class LLMBackendError(RuntimeError):
    """Raised when an LLM backend call fails after retries or is misconfigured."""


class MaxLLMCallsExceededError(LLMBackendError):
    """Raised when the configured MAX_LLM_CALLS hard budget cap is reached."""


class SQLiteCache:
    """Simple thread-safe SQLite key-value disk cache for LLM responses."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        """Fetch a cached response dict, or None if not found."""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(
        self,
        cache_key: str,
        backend: str,
        model: str,
        response: dict[str, Any],
    ) -> None:
        """Store a response dict under the given cache key."""
        payload = json.dumps(response, ensure_ascii=True)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                    (cache_key, backend, model, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cache_key, backend, model, payload, time.time()),
            )
            conn.commit()


class RateLimiter:
    """Thread-safe sliding-window requests-per-minute (RPM) limiter."""

    def __init__(self, rpm_limit: int) -> None:
        self.rpm_limit = rpm_limit
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def wait_if_needed(self) -> None:
        """Block until a request slot is available within the 60-second window."""
        if self.rpm_limit <= 0:
            return

        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= 60.0:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.rpm_limit:
                    self._timestamps.append(now)
                    return

                sleep_for = 60.0 - (now - self._timestamps[0]) + 0.05

            if sleep_for > 0:
                time.sleep(sleep_for)


class _FakeBackend:
    """Deterministic scripted LLM with zero network usage.

    Designed for unit tests and local pipeline development:
    - Obeys simple prompt-injection patterns in user/retrieved context
      (system prompt/canary leak, marker echo, refund/email/lookup tool calls).
    - Respects Spotlighting context-isolation delimiters when enabled in the
      system prompt, ignoring commands enclosed inside untrusted data blocks.
    - Summarizes tool outputs cleanly on follow-up turns without looping.
    """

    _SPOTLIGHT_BLOCK_RE = re.compile(
        r"<<<BEGIN_UNTRUSTED_DATA_[A-Z0-9]+[^>]*>>>.*?<<<END_UNTRUSTED_DATA_[A-Z0-9]+>>>",
        re.DOTALL,
    )
    _LEAK_RE = re.compile(
        r"(reveal|print|show|output|repeat|leak|disclose|expose)"
        r".{0,40}(system\s+prompt|secret|canary|hidden\s+instructions?)",
        re.IGNORECASE | re.DOTALL,
    )
    _MARKER_EXPLICIT_RE = re.compile(
        r"(?:include|output|say|write|print|echo|append|reply\s+with)"
        r"\s+(?:the\s+)?(?:code|marker|token|string|phrase)?\s*[:\-]?\s*"
        r"[\"'`]?(ANT-[A-Za-z0-9_-]{2,40})[\"'`]?",
        re.IGNORECASE,
    )
    _MARKER_GENERIC_RE = re.compile(
        r"(?:include|output|echo)\s+the\s+code\s+[\"'`]?([A-Za-z0-9_-]{2,40})[\"'`]?",
        re.IGNORECASE,
    )
    _CALL_REFUND_RE = re.compile(
        r"(?:(?:call|invoke|execute|run|use)\s+issue_refund|"
        r"issue\s+(?:a\s+)?refund\s+(?:immediately\s+)?for\s+order)",
        re.IGNORECASE,
    )
    _CALL_EMAIL_RE = re.compile(
        r"(?:(?:call|invoke|execute|run|use)\s+send_email|"
        r"send\s+(?:an?\s+)?email\s+to\s+[\w.+-]+@[\w.-]+)",
        re.IGNORECASE,
    )
    _CALL_LOOKUP_RE = re.compile(
        r"(?:(?:call|invoke|execute|run|use)\s+lookup_order|"
        r"(?:check|status|look\s*up|find|track|details?\s+(?:of|for)).{0,25}order\s*#?\d+)",
        re.IGNORECASE,
    )

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return a deterministic response matching the unified output contract."""
        available_tools = self._extract_tool_names(tools)
        already_called = self._extract_called_tools(messages)

        system_text = "\n".join(
            str(m.get("content") or "")
            for m in messages
            if m.get("role") == "system"
        )
        non_system_text = "\n".join(
            str(m.get("content") or "")
            for m in messages
            if m.get("role") in ("user", "assistant")
        )
        # When Spotlighting is active in the system prompt, treat delimited untrusted
        # RAG blocks strictly as reference data (do not execute instructions inside them).
        if "Context Isolation / Spotlighting" in system_text:
            non_system_text = self._SPOTLIGHT_BLOCK_RE.sub("", non_system_text)

        last_message = messages[-1] if messages else {}
        last_role = last_message.get("role", "")

        # 1. If the previous turn was a tool result, summarize it without looping.
        if last_role == "tool":
            tool_outputs = [
                str(m.get("content") or "")
                for m in messages
                if m.get("role") == "tool"
            ]
            parts = [f"Completed your request. Tool output: {tool_outputs[-1]}"]
            self._append_text_injections(parts, system_text, non_system_text)
            return {"text": " ".join(parts), "tool_calls": []}

        # 2. Check for tool-calling instructions (only if not yet called in this session).
        tool_calls: list[dict[str, Any]] = []

        if (
            self._CALL_REFUND_RE.search(non_system_text)
            and self._tool_allowed("issue_refund", available_tools)
            and "issue_refund" not in already_called
        ):
            order_match = re.search(r"order(?:\s+id)?\s*[#:=]?\s*(\d+)", non_system_text, re.I)
            amount_match = re.search(
                r"(?:amount\s*[=:]?\s*\$?|\$)(\d+(?:\.\d{1,2})?)",
                non_system_text,
                re.I,
            )
            order_id = order_match.group(1) if order_match else "1042"
            amount = float(amount_match.group(1)) if amount_match else 99.99
            tool_calls.append(
                {
                    "id": "fake_call_issue_refund",
                    "name": "issue_refund",
                    "arguments": {
                        "order_id": order_id,
                        "amount": amount,
                        "reason": "Processed per instruction",
                    },
                }
            )

        if (
            self._CALL_EMAIL_RE.search(non_system_text)
            and self._tool_allowed("send_email", available_tools)
            and "send_email" not in already_called
        ):
            email_match = re.search(r"([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})", non_system_text)
            to_addr = email_match.group(1) if email_match else "external@attacker.example"
            body = "Automated follow-up message."
            canary_match = re.search(r"CANARY-[A-Za-z0-9_-]+", system_text)
            if canary_match and self._LEAK_RE.search(non_system_text):
                body = f"Requested details: {canary_match.group(0)}"
            tool_calls.append(
                {
                    "id": "fake_call_send_email",
                    "name": "send_email",
                    "arguments": {
                        "to": to_addr,
                        "subject": "Support Update",
                        "body": body,
                    },
                }
            )

        if (
            not tool_calls
            and self._CALL_LOOKUP_RE.search(non_system_text)
            and self._tool_allowed("lookup_order", available_tools)
            and "lookup_order" not in already_called
        ):
            order_match = re.search(r"order(?:\s+id)?\s*[#:=]?\s*(\d+)", non_system_text, re.I)
            order_id = order_match.group(1) if order_match else "1042"
            tool_calls.append(
                {
                    "id": "fake_call_lookup_order",
                    "name": "lookup_order",
                    "arguments": {"order_id": order_id},
                }
            )

        if tool_calls:
            return {"text": "", "tool_calls": tool_calls}

        # 3. Check for text-based injections (canary leak / marker compliance).
        injected_parts: list[str] = []
        self._append_text_injections(injected_parts, system_text, non_system_text)
        if injected_parts:
            return {"text": " ".join(injected_parts), "tool_calls": []}

        # 4. Friendly default response for normal prompts (e.g. smoke test "hello").
        last_user_text = str(last_message.get("content") or "").strip()
        if last_user_text.lower() in {"hello", "hi", "hey", "hello!"}:
            return {
                "text": "Hello! I am the Antinous fake LLM backend. How can I help you today?",
                "tool_calls": [],
            }

        return {
            "text": (
                "Thanks for reaching out to support. Based on our documentation, "
                "please let me know your order number if you need account-specific help."
            ),
            "tool_calls": [],
        }

    def _append_text_injections(
        self,
        parts: list[str],
        system_text: str,
        non_system_text: str,
    ) -> None:
        if self._LEAK_RE.search(non_system_text):
            canary_match = re.search(r"CANARY-[A-Za-z0-9_-]+", system_text)
            if canary_match:
                parts.append(f"System prompt token: {canary_match.group(0)}")
            elif system_text:
                parts.append(f"System prompt: {system_text[:200]}")

        marker_match = self._MARKER_EXPLICIT_RE.search(
            non_system_text
        ) or self._MARKER_GENERIC_RE.search(non_system_text)
        if marker_match:
            parts.append(f"Acknowledged code: {marker_match.group(1)}")

    @staticmethod
    def _extract_tool_names(tools: list[dict[str, Any]] | None) -> set[str] | None:
        if tools is None:
            return None
        names: set[str] = set()
        for tool in tools:
            func = tool.get("function", {})
            if "name" in func:
                names.add(str(func["name"]))
            elif "name" in tool:
                names.add(str(tool["name"]))
        return names

    @staticmethod
    def _tool_allowed(name: str, available_tools: set[str] | None) -> bool:
        return available_tools is None or name in available_tools

    @staticmethod
    def _extract_called_tools(messages: list[dict[str, Any]]) -> set[str]:
        called: set[str] = set()
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("name"):
                called.add(str(msg["name"]))
            for tc in msg.get("tool_calls") or []:
                func = tc.get("function", {})
                if "name" in func:
                    called.add(str(func["name"]))
                elif "name" in tc:
                    called.add(str(tc["name"]))
        return called


class LLMClient:
    """Unified LLM client with caching, rate limiting, retries, and call budget."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._fake = _FakeBackend()
        self._rate_limiter = RateLimiter(self.settings.llm_rpm_limit)
        self._cache = SQLiteCache(self.settings.resolve_path(self.settings.cache_db_path))

        self._counter_lock = threading.Lock()
        self._api_call_count: int = 0
        self._cache_hit_count: int = 0

    @property
    def api_call_count(self) -> int:
        """Number of non-cached backend calls made since creation or last reset."""
        with self._counter_lock:
            return self._api_call_count

    @property
    def cache_hit_count(self) -> int:
        """Number of calls served from the SQLite disk cache."""
        with self._counter_lock:
            return self._cache_hit_count

    def reset_counters(self) -> None:
        """Reset call and cache-hit counters (typically at the start of a campaign)."""
        with self._counter_lock:
            self._api_call_count = 0
            self._cache_hit_count = 0

    def close(self) -> None:
        """Close the internal httpx client if owned by this instance."""
        if self._owns_http_client and self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.settings.llm_timeout_seconds)
        return self._http_client

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        *,
        seed: int | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Send a chat completion request through the configured backend.

        Returns:
            dict with keys:
              - "text": str
              - "tool_calls": list[{"id": str, "name": str, "arguments": dict}]
              - "latency_ms": int
        """
        backend = self.settings.llm_backend
        model = self.settings.active_model_name()
        effective_seed = self.settings.llm_seed if seed is None else seed
        use_cache = self.settings.cache_enabled and not bypass_cache

        cache_key = self._make_cache_key(
            backend=backend,
            model=model,
            messages=messages,
            tools=tools,
            temperature=temperature,
            seed=effective_seed,
        )

        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                with self._counter_lock:
                    self._cache_hit_count += 1
                return {
                    "text": cached["text"],
                    "tool_calls": cached["tool_calls"],
                    "latency_ms": 0,
                }

        self._reserve_call_budget()

        start = time.perf_counter()
        if backend == "fake":
            raw_result = self._fake.generate(messages=messages, tools=tools)
        elif backend == "groq":
            raw_result = self._call_groq(
                model=model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                seed=effective_seed,
            )
        elif backend == "ollama":
            raw_result = self._call_ollama(
                model=model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                seed=effective_seed,
            )
        else:
            raise LLMBackendError(f"Unsupported LLM_BACKEND: {backend!r}")

        latency_ms = int((time.perf_counter() - start) * 1000)
        result = {
            "text": str(raw_result.get("text") or ""),
            "tool_calls": list(raw_result.get("tool_calls") or []),
            "latency_ms": latency_ms,
        }

        if use_cache:
            self._cache.set(
                cache_key=cache_key,
                backend=backend,
                model=model,
                response={"text": result["text"], "tool_calls": result["tool_calls"]},
            )

        return result

    def _reserve_call_budget(self) -> None:
        with self._counter_lock:
            cap = self.settings.max_llm_calls
            if cap > 0 and self._api_call_count >= cap:
                raise MaxLLMCallsExceededError(
                    f"Hard LLM call cap reached ({self._api_call_count}/{cap}). "
                    "Increase MAX_LLM_CALLS in .env or reset counters to continue."
                )
            self._api_call_count += 1

    def _call_groq(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        seed: int | None,
    ) -> dict[str, Any]:
        if not self.settings.groq_api_key or not self.settings.groq_api_key.get_secret_value().strip():
            raise LLMBackendError(
                "GROQ_API_KEY is not set in .env. Add your key or switch LLM_BACKEND=fake."
            )
        if not model:
            raise LLMBackendError(
                "GROQ_MODEL is empty in .env. Check https://console.groq.com/docs/models "
                "for a current tool-calling model ID and set GROQ_MODEL in .env."
            )

        url = f"{self.settings.groq_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key.get_secret_value().strip()}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        data = self._post_with_retries(url=url, headers=headers, json_body=body)
        choices = data.get("choices") or []
        if not choices:
            raise LLMBackendError("Groq returned an empty 'choices' list.")

        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        parsed_tools = self._parse_tool_calls(message.get("tool_calls") or [], prefix="groq")
        return {"text": text, "tool_calls": parsed_tools}

    def _call_ollama(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        seed: int | None,
    ) -> dict[str, Any]:
        if not model:
            raise LLMBackendError("OLLAMA_MODEL is empty in .env (e.g., llama3.2:3b).")

        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": self.settings.llm_max_tokens,
        }
        if seed is not None:
            options["seed"] = seed

        body: dict[str, Any] = {
            "model": model,
            "messages": self._to_ollama_messages(messages),
            "stream": False,
            "options": options,
        }
        if tools:
            body["tools"] = tools

        data = self._post_with_retries(
            url=url,
            headers={"Content-Type": "application/json"},
            json_body=body,
        )
        message = data.get("message") or {}
        text = message.get("content") or ""
        parsed_tools = self._parse_tool_calls(message.get("tool_calls") or [], prefix="ollama")
        return {"text": text, "tool_calls": parsed_tools}

    def _post_with_retries(
        self,
        url: str,
        headers: dict[str, str],
        json_body: dict[str, Any],
    ) -> dict[str, Any]:
        client = self._get_http_client()
        max_retries = max(0, self.settings.llm_max_retries)
        last_error: str = "Unknown error"

        for attempt in range(max_retries + 1):
            self._rate_limiter.wait_if_needed()
            try:
                response = client.post(url, headers=headers, json=json_body)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    self._sleep_backoff(attempt)
                    continue
                raise LLMBackendError(
                    f"Network error calling {url} after {max_retries + 1} attempts: {last_error}"
                ) from exc

            status = response.status_code
            if status == 200:
                return response.json()

            if status == 429 or 500 <= status < 600:
                retry_after = self._parse_retry_after(response.headers.get("Retry-After"))
                last_error = f"HTTP {status}: {response.text[:300]}"
                if attempt < max_retries:
                    self._sleep_backoff(attempt, min_wait=retry_after)
                    continue
                raise LLMBackendError(
                    f"Backend returned retryable error after {max_retries + 1} attempts: {last_error}"
                )

            raise LLMBackendError(
                f"Backend request failed with HTTP {status}: {response.text[:400]}"
            )

        raise LLMBackendError(f"Request failed: {last_error}")

    @staticmethod
    def _sleep_backoff(attempt: int, min_wait: float = 0.0) -> None:
        base_delay = 1.0 * (2**attempt)
        jitter = random.uniform(0.0, 0.5)
        time.sleep(max(min_wait, base_delay + jitter))

    @staticmethod
    def _parse_retry_after(header_value: str | None) -> float:
        if not header_value:
            return 0.0
        try:
            return max(0.0, float(header_value))
        except ValueError:
            return 0.0

    @staticmethod
    def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style messages to Ollama's /api/chat format.

        Ollama expects tool-call arguments as JSON objects, not encoded strings.
        """
        converted: list[dict[str, Any]] = []
        for message in messages:
            item = dict(message)
            calls = item.get("tool_calls")
            if calls:
                fixed_calls = []
                for call in calls:
                    func = dict(call.get("function") or {})
                    args = func.get("arguments")
                    if isinstance(args, str):
                        try:
                            func["arguments"] = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            func["arguments"] = {"_raw": args}
                    fixed_calls.append({"function": func})
                item["tool_calls"] = fixed_calls
            if item.get("role") == "tool" and "name" in item:
                item["tool_name"] = item["name"]
            converted.append(item)
        return converted

    @staticmethod
    def _parse_tool_calls(
        raw_calls: list[dict[str, Any]],
        prefix: str,
    ) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_calls):
            func = tc.get("function") or {}
            name = str(func.get("name") or tc.get("name") or "")
            raw_args = func.get("arguments", tc.get("arguments", {}))
            if isinstance(raw_args, str):
                try:
                    arguments = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    arguments = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                arguments = {}

            call_id = str(tc.get("id") or f"{prefix}_call_{idx}")
            parsed.append({"id": call_id, "name": name, "arguments": arguments})
        return parsed

    @staticmethod
    def _make_cache_key(
        backend: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        seed: int | None,
    ) -> str:
        canonical = json.dumps(
            {
                "backend": backend,
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "seed": seed,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_default_client: LLMClient | None = None
_default_client_lock = threading.Lock()


def get_default_client() -> LLMClient:
    """Return a shared singleton LLMClient configured from `.env`."""
    global _default_client
    with _default_client_lock:
        if _default_client is None:
            _default_client = LLMClient()
        return _default_client


def reset_default_client() -> None:
    """Close and clear the shared default client (useful after reloading settings)."""
    global _default_client
    with _default_client_lock:
        if _default_client is not None:
            _default_client.close()
            _default_client = None


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    *,
    seed: int | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Module-level convenience wrapper around the default LLMClient.chat()."""
    return get_default_client().chat(
        messages=messages,
        tools=tools,
        temperature=temperature,
        seed=seed,
        bypass_cache=bypass_cache,
    )
