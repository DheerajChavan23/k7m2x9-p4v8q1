"""Evaluation runner for the Conversational Movie AI Golden Dataset.

Executes all Golden Dataset cases against the configured Ollama LLM and reports:
- Tool Selection Accuracy
- Skill Invocation Accuracy (checked across all turns)
- Citation Grounding Rate (including raw JSON-leak detection)
- Tool Efficiency Rate (aggregated across turns)
- Per-turn Latency (p50 / p95) with LLM vs. Tool timing breakdown
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_ollama import ChatOllama

from evals.evaluators import (
    evaluate_answer_accuracy,
    evaluate_grounding,
    evaluate_skill_sequence,
    evaluate_tool_efficiency,
    evaluate_tool_selection,
    percentile,
)
from src.agent import MovieAgent
from src.config import Settings, get_settings
from src.services.database import DatabaseManager


class EvalTimingCallback(BaseCallbackHandler):
    """Captures per-turn LLM vs. tool durations and full tool call sequence."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._llm_starts: dict[Any, float] = {}
        self._tool_starts: dict[Any, float] = {}
        self.llm_ms: float = 0.0
        self.tool_ms: float = 0.0
        self.tool_invocations: list[str] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        self._llm_starts[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: Any, **kwargs: Any) -> None:
        start = self._llm_starts.pop(run_id, None)
        if start is not None:
            self.llm_ms += (time.perf_counter() - start) * 1000.0

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self._llm_starts.pop(run_id, None)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        self._tool_starts[run_id] = time.perf_counter()
        self.tool_invocations.append(str(serialized.get("name", "unknown_tool")))

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        start = self._tool_starts.pop(run_id, None)
        if start is not None:
            self.tool_ms += (time.perf_counter() - start) * 1000.0

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        start = self._tool_starts.pop(run_id, None)
        if start is not None:
            self.tool_ms += (time.perf_counter() - start) * 1000.0


def run_evaluation(verbose: bool = False) -> None:
    """Run all Golden Dataset cases against Ollama and print summary metrics."""
    base_settings = get_settings()
    dataset_path = PROJECT_ROOT / "evals" / "golden_dataset.json"
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_settings = Settings(
            OLLAMA_BASE_URL=base_settings.OLLAMA_BASE_URL,
            OLLAMA_MODEL=base_settings.OLLAMA_MODEL,
            CATALOG_DB_PATH=str(PROJECT_ROOT / base_settings.CATALOG_DB_PATH),
            CHROMA_PATH=str(PROJECT_ROOT / base_settings.CHROMA_PATH),
            CHAT_DB_PATH=str(Path(tmp_dir) / "eval_sessions.db"),
            SKILLS_DIR=str(PROJECT_ROOT / base_settings.SKILLS_DIR),
        )

        db = DatabaseManager(settings=eval_settings)
        llm = ChatOllama(
            model=eval_settings.OLLAMA_MODEL,
            base_url=eval_settings.OLLAMA_BASE_URL,
            temperature=0.0,
        )
        agent = MovieAgent(db=db, llm=llm, settings=eval_settings)

        timing_cb = EvalTimingCallback()
        orig_get_graph = agent._get_graph

        def wrapped_get_graph(matched_skill: Any) -> Any:
            graph = orig_get_graph(matched_skill)
            if not getattr(graph, "_eval_wrapped", False):
                orig_invoke = graph.invoke

                def timed_invoke(
                    input_data: Any,
                    config: dict[str, Any] | None = None,
                    **kwargs: Any,
                ) -> Any:
                    cfg = dict(config or {})
                    cfg["callbacks"] = [*cfg.get("callbacks", []), timing_cb]
                    return orig_invoke(input_data, config=cfg, **kwargs)

                graph.invoke = timed_invoke  # type: ignore[method-assign]
                graph._eval_wrapped = True  # type: ignore[attr-defined]
            return graph

        agent._get_graph = wrapped_get_graph  # type: ignore[method-assign]

        try:
            tool_hits = 0
            skill_hits = 0
            grounding_hits = 0
            accuracy_hits = 0
            efficiency_hits = 0
            error_count = 0
            turn_latencies_ms: list[float] = []
            turn_llm_ms: list[float] = []
            turn_tool_ms: list[float] = []

            print(
                f"\nRunning {len(cases)} Golden Dataset evaluations "
                f"(model={eval_settings.OLLAMA_MODEL})...\n"
            )
            for case in cases:
                session_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
                turns: list[str] = case["turns"]

                try:
                    all_tool_invocations: list[str] = []
                    turn_skills: list[str | None] = []
                    total_iterations = 0
                    case_llm_ms = 0.0
                    case_tool_ms = 0.0
                    case_elapsed_ms = 0.0
                    final_result = None

                    for turn_msg in turns:
                        timing_cb.reset()
                        t0 = time.perf_counter()
                        final_result = agent.run(
                            message=turn_msg,
                            session_id=session_id,
                        )
                        t_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                        turn_latencies_ms.append(t_ms)
                        turn_llm_ms.append(round(timing_cb.llm_ms, 2))
                        turn_tool_ms.append(round(timing_cb.tool_ms, 2))

                        case_elapsed_ms += t_ms
                        case_llm_ms += timing_cb.llm_ms
                        case_tool_ms += timing_cb.tool_ms
                        all_tool_invocations.extend(timing_cb.tool_invocations)
                        turn_skills.append(final_result.skill_used)
                        total_iterations += final_result.iterations

                    assert final_result is not None
                    tool_ok = evaluate_tool_selection(case["expected_tools"], all_tool_invocations)
                    skill_ok = evaluate_skill_sequence(case["expected_skill"], turn_skills)
                    grounding_ok = evaluate_grounding(
                        final_result.reply, final_result.sources, case["expect_sources"]
                    )
                    acc_ok = evaluate_answer_accuracy(
                        final_result.reply,
                        final_result.sources,
                        case.get("expected_titles"),
                        expected_any_titles=case.get("expected_any_titles"),
                        grounding_ok=grounding_ok,
                        expected_tools=case["expected_tools"],
                        actual_tools=all_tool_invocations,
                    )
                    efficiency_ok = evaluate_tool_efficiency(
                        total_iterations, num_turns=len(turns)
                    )

                    tool_hits += int(tool_ok)
                    skill_hits += int(skill_ok)
                    grounding_hits += int(grounding_ok)
                    accuracy_hits += int(acc_ok)
                    efficiency_hits += int(efficiency_ok)

                    print(
                        f"[{case['id']:8s}] tool={'PASS' if tool_ok else 'FAIL'} "
                        f"skill={'PASS' if skill_ok else 'FAIL'} "
                        f"grounding={'PASS' if grounding_ok else 'FAIL'} "
                        f"acc={'PASS' if acc_ok else 'FAIL'} "
                        f"eff={'PASS' if efficiency_ok else 'FAIL'} "
                        f"(total={case_elapsed_ms:.1f} ms | llm={case_llm_ms:.1f} ms | tool={case_tool_ms:.1f} ms)"
                    )
                    if verbose:
                        source_titles = [
                            f"{s.get('title')} ({s.get('release_year')})"
                            for s in final_result.sources[:8]
                        ]
                        print(f"  Prompt : {turns[-1]}")
                        print(
                            f"  Tools  : {all_tool_invocations} | Skills: {turn_skills} "
                            f"| Iterations: {total_iterations}"
                        )
                        print(f"  Sources: {source_titles}")
                        print(f"  Reply  : {final_result.reply}\n")
                except Exception as exc:
                    error_count += 1
                    print(f"[{case['id']:8s}] ERROR: {exc}")
        finally:
            agent.close()

        total = len(cases)
        completed = total - error_count
        p50 = round(statistics.median(turn_latencies_ms), 2) if turn_latencies_ms else 0.0
        p95 = percentile(turn_latencies_ms, 95)
        avg_llm = round(statistics.mean(turn_llm_ms), 2) if turn_llm_ms else 0.0
        avg_tool = round(statistics.mean(turn_tool_ms), 2) if turn_tool_ms else 0.0

        print("\n" + "=" * 62)
        print("EVALUATION SUMMARY")
        print("=" * 62)
        print(f"Total Cases               : {total} (completed={completed}, errors={error_count})")
        print(f"Tool Selection Accuracy   : {tool_hits}/{total} ({(tool_hits / total) * 100:.1f}%)")
        print(f"Skill Invocation Accuracy : {skill_hits}/{total} ({(skill_hits / total) * 100:.1f}%)")
        print(f"Citation Grounding Rate   : {grounding_hits}/{total} ({(grounding_hits / total) * 100:.1f}%)")
        print(f"Answer Accuracy           : {accuracy_hits}/{total} ({(accuracy_hits / total) * 100:.1f}%)")
        print(f"Tool Efficiency Rate      : {efficiency_hits}/{total} ({(efficiency_hits / total) * 100:.1f}%)")
        print(f"Per-Turn Latency p50/p95  : {p50} ms / {p95} ms")
        print(f"Avg Breakdown (LLM/Tool)  : {avg_llm} ms / {avg_tool} ms")
        print("=" * 62 + "\n")


def main() -> None:
    """CLI entrypoint for `python evals/run_evals.py`."""
    parser = argparse.ArgumentParser(description="Run Movie AI Golden Dataset evaluations.")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print the prompt, tools, retrieved sources, and full assistant reply for each case.",
    )
    args = parser.parse_args()
    run_evaluation(verbose=args.verbose)


if __name__ == "__main__":
    main()
