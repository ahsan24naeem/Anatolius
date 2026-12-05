"""Phase 0 smoke test: sends 'hello' through the configured LLM backend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402
from llm.client import LLMClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Antinous Phase 0 LLM smoke test.")
    parser.add_argument(
        "--bypass-cache",
        action="store_true",
        help="Force a live backend call instead of reading the SQLite cache.",
    )
    args = parser.parse_args()

    settings = reload_settings()
    client = LLMClient(settings=settings)
    try:
        print(f"Backend      : {settings.llm_backend}")
        print(f"Model        : {settings.active_model_name() or '(not set)'}")
        print(f"Cache enabled: {settings.cache_enabled} (bypass={args.bypass_cache})")

        messages = [{"role": "user", "content": "hello"}]
        response = client.chat(
            messages=messages,
            tools=None,
            temperature=settings.llm_temperature,
            bypass_cache=args.bypass_cache,
        )

        print("-" * 60)
        print(f"Response text: {response['text']}")
        print(f"Tool calls   : {response['tool_calls']}")
        print(f"Latency (ms) : {response['latency_ms']}")
        print(f"API calls    : {client.api_call_count}")
        print(f"Cache hits   : {client.cache_hit_count}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
