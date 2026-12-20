"""Conversational MovieAgent powered by LangGraph, ChatOllama, and Langfuse.

Connects `SkillLoader`, `ChatOllama` (or any injected LangChain `BaseChatModel`),
`structured_search`/`semantic_search` LangChain tools, `SqliteSaver` session memory,
and Langfuse callback tracing for grounded multi-turn chat.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent.prompts import SYSTEM_PROMPT, build_system_prompt
from src.agent.skills import SkillDefinition, SkillLoader
from src.config import Settings, get_settings
from src.observability import MetricsRegistry, get_langfuse_handler
from src.services.database import DatabaseManager
from src.tools import build_langchain_tools

MAX_TOOL_ROUNDS = 5


@dataclass
class AgentResult:
    """Structured output produced by `MovieAgent.run`."""

    session_id: str
    reply: str
    sources: list[dict[str, Any]]
    tools_used: list[str]
    skill_used: str | None
    trace_id: str
    iterations: int = 1


class MovieAgent:
    """Multi-turn conversational movie agent built on LangGraph + Ollama."""

    def __init__(
        self,
        db: DatabaseManager,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        skill_loader: SkillLoader | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.llm: BaseChatModel = llm or ChatOllama(
            model=self.settings.OLLAMA_MODEL,
            base_url=self.settings.OLLAMA_BASE_URL,
            temperature=0.0,
        )
        self.skill_loader = skill_loader or SkillLoader(self.settings.SKILLS_DIR)
        self.metrics = metrics or MetricsRegistry()
        self.tools = build_langchain_tools(self.db)

        chat_db_path = Path(self.settings.CHAT_DB_PATH)
        chat_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(chat_db_path), check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)
        self._graph = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self._checkpointer,
        )
        self._skill_graphs: dict[str, Any] = {}

    def _get_graph(self, matched_skill: SkillDefinition | None) -> Any:
        """Return the base agent graph or a cached skill-augmented graph."""
        if matched_skill is None:
            return self._graph
        if matched_skill.name not in self._skill_graphs:
            self._skill_graphs[matched_skill.name] = create_agent(
                model=self.llm,
                tools=self.tools,
                system_prompt=build_system_prompt(matched_skill),
                checkpointer=self._checkpointer,
            )
        return self._skill_graphs[matched_skill.name]

    def close(self) -> None:
        """Close the underlying SQLite checkpointer connection."""
        self._conn.close()

    def run(
        self,
        message: str,
        session_id: str | None = None,
        trace_id: str | None = None,
    ) -> AgentResult:
        """Process one user turn with multi-turn memory, tool execution, and Langfuse tracing."""
        active_session_id = session_id or str(uuid.uuid4())
        active_trace_id = trace_id or str(uuid.uuid4())

        matched_skill = self.skill_loader.match_skill(message)
        skill_name = matched_skill.name if matched_skill else None
        graph = self._get_graph(matched_skill)

        callbacks: list[Any] = []
        lf_handler = get_langfuse_handler(
            self.settings,
            session_id=active_session_id,
            trace_id=active_trace_id,
            tags=[skill_name] if skill_name else [],
        )
        if lf_handler is not None:
            callbacks.append(lf_handler)

        config: dict[str, Any] = {
            "configurable": {"thread_id": active_session_id},
            "recursion_limit": MAX_TOOL_ROUNDS * 2 + 2,
        }
        if callbacks:
            config["callbacks"] = callbacks
        if lf_handler is not None:
            config["metadata"] = {
                "langfuse_session_id": active_session_id,
                "langfuse_tags": [skill_name] if skill_name else [],
            }

        state = graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )

        messages = state.get("messages", [])
        reply, tools_used, sources, iterations, has_tool_results, input_tokens, output_tokens = (
            self._extract_turn_outputs(messages)
        )

        if tools_used and not has_tool_results:
            reply = (
                "I'm sorry, I couldn't find any movies matching your request in my collection. "
                "Could you provide a few more details about what you're looking for, or perhaps "
                "try a different genre, movie title, or release year? I'd be happy to help you explore!"
            )

        self.metrics.record_llm_call(input_tokens=input_tokens, output_tokens=output_tokens)
        for _ in range(max(0, iterations - 1)):
            self.metrics.record_llm_call(input_tokens=0, output_tokens=0)
        self.metrics.record_agent_turn(iterations=iterations, skill_used=skill_name)
        for tool_name in tools_used:
            self.metrics.record_tool_call(tool_name)

        self.db.save_message(active_session_id, "user", message)
        self.db.save_message(
            active_session_id,
            "assistant",
            reply,
            tools_used=tools_used,
            skill_used=skill_name,
        )

        return AgentResult(
            session_id=active_session_id,
            reply=reply,
            sources=sources,
            tools_used=tools_used,
            skill_used=skill_name,
            trace_id=active_trace_id,
            iterations=iterations,
        )

    def clear_session(self, session_id: str) -> bool:
        """Clear both persisted chat history and LangGraph checkpoint memory for `session_id`."""
        deleted_rows = self.db.delete_session(session_id)
        self._checkpointer.delete_thread(session_id)
        return deleted_rows > 0

    @staticmethod
    def _extract_turn_outputs(
        messages: list[Any],
    ) -> tuple[str, list[str], list[dict[str, Any]], int, bool, int, int]:
        """Extract reply, tools used, sources, iteration count, result flag, and token counts."""
        last_human_idx = -1
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx

        turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
        tools_used: list[str] = []
        sources_by_id: dict[int, dict[str, Any]] = {}
        has_tool_results = False
        iterations = 0
        input_tokens = 0
        output_tokens = 0
        reply = ""

        for msg in turn_messages:
            if isinstance(msg, AIMessage):
                iterations += 1
                usage = getattr(msg, "usage_metadata", None) or {}
                if isinstance(usage, dict):
                    input_tokens += int(usage.get("input_tokens") or 0)
                    output_tokens += int(usage.get("output_tokens") or 0)
                if msg.content:
                    reply = str(msg.content)
            elif isinstance(msg, ToolMessage):
                if msg.name and msg.name not in tools_used:
                    tools_used.append(msg.name)
                try:
                    payload = json.loads(str(msg.content))
                    results = payload.get("results", [])
                    if results:
                        has_tool_results = True
                    for item in results:
                        mid = item.get("movie_id")
                        if mid is not None and mid not in sources_by_id:
                            sources_by_id[int(mid)] = item
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue

        return (
            reply,
            tools_used,
            list(sources_by_id.values()),
            max(iterations, 1),
            has_tool_results,
            input_tokens,
            output_tokens,
        )
