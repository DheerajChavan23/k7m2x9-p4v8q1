"""Standalone debug script to inspect the full MovieAgent (LangGraph + Ollama) data flow.

Zero modifications to `src/`.
Usage:
    python scripts/debug_trace.py "recommend horror movies from 2020"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import MovieAgent
from src.config import get_settings
from src.services.database import DatabaseManager


class DebugTraceCallback(BaseCallbackHandler):
    """LangChain callback handler that logs LLM and tool handoffs to stdout."""

    def __init__(self) -> None:
        self.llm_calls = 0

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self.llm_calls += 1
        flat = messages[0] if messages else []
        print("\n" + "-" * 70)
        print(f"2.{self.llm_calls} LLM CALL -> ollama")
        print("-" * 70)
        print(f"Messages sent ({len(flat)}): {[m.type for m in flat]}")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        if not response.generations or not response.generations[0]:
            return
        msg = response.generations[0][0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            for tc in tool_calls:
                print(f"Tool Request : {tc.get('name')}({tc.get('args')})")
        else:
            content = str(getattr(msg, "content", "") or "")
            print(f"Final Text   : {content[:200]}...")

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        name = serialized.get("name", "unknown_tool")
        print(f"\n   [TOOL START] {name}({input_str})")

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        raw = getattr(output, "content", output)
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            print(f"   [TOOL RESULT] {str(raw)[:200]}")
            return

        if isinstance(data, list):
            print(f"   [TOOL RESULT] {len(data)} rows")
            for r in data[:3]:
                if isinstance(r, dict):
                    print(
                        f"     - {r.get('title')} ({r.get('release_year')}) "
                        f"| rating={r.get('vote_average')} | id={r.get('movie_id')}"
                    )
        else:
            print(f"   [TOOL RESULT] {str(data)[:200]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace MovieAgent data handoffs step by step.")
    parser.add_argument("message", help="User query to trace.")
    parser.add_argument("--session-id", default="debug-session", help="Session ID for multi-turn.")
    args = parser.parse_args()

    settings = get_settings()
    db = DatabaseManager(settings=settings)
    agent = MovieAgent(db=db, settings=settings)

    print("\n" + "=" * 70)
    print("1. INPUT & SKILL ROUTING")
    print("=" * 70)
    print(f"User Message : {args.message}")
    print(f"Session ID   : {args.session_id}")
    print(f"LLM Model    : {settings.OLLAMA_MODEL} ({settings.OLLAMA_BASE_URL})")
    matched = agent.skill_loader.match_skill(args.message)
    print(f"Matched Skill: {matched.name if matched else None}")

    # Inject DebugTraceCallback into whichever graph _get_graph returns
    graph = agent._get_graph(matched)
    orig_invoke = graph.invoke
    tracer = DebugTraceCallback()

    def traced_invoke(input_data: Any, config: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        cfg = dict(config or {})
        cfg["callbacks"] = [*cfg.get("callbacks", []), tracer]
        return orig_invoke(input_data, config=cfg, **kwargs)

    graph.invoke = traced_invoke  # type: ignore[method-assign]
    try:
        result = agent.run(message=args.message, session_id=args.session_id)
    finally:
        graph.invoke = orig_invoke  # type: ignore[method-assign]
        agent.close()

    print("\n" + "=" * 70)
    print("3. FINAL AGENT RESULT & PERSISTENCE")
    print("=" * 70)
    print(f"Trace ID     : {result.trace_id}")
    print(f"Tools Used   : {result.tools_used}")
    print(f"Skill Used   : {result.skill_used}")
    print(f"Iterations   : {result.iterations}")
    print(f"Sources Count: {len(result.sources)}")
    print(f"\nFinal Reply:\n{result.reply}\n")


if __name__ == "__main__":
    main()
