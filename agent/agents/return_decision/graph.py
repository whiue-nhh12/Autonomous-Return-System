"""LangGraph wrapper for deterministic return eligibility evaluation."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent.agents.return_decision.agent import ReturnDecisionAgent
from agent.agents.return_decision.state.result import ReturnDecisionRequest, ReturnDecisionResult
from observability.context import bind_context, current_trace_id
from observability.events import log_event


_LOGGER = logging.getLogger(__name__)


class ReturnDecisionGraphState(TypedDict, total=False):
    request: ReturnDecisionRequest
    result: ReturnDecisionResult


class ReturnDecisionAgentGraph:
    def __init__(self, agent: ReturnDecisionAgent | None = None) -> None:
        self.agent = agent or ReturnDecisionAgent()
        builder = StateGraph(ReturnDecisionGraphState)
        builder.add_node("evaluate", self._evaluate)
        builder.add_edge(START, "evaluate")
        builder.add_edge("evaluate", END)
        self.graph = builder.compile()

    def invoke(self, request: ReturnDecisionRequest) -> ReturnDecisionResult:
        started = perf_counter()
        trace_id = str(request.request_id)
        parent_trace_id = current_trace_id()
        with bind_context(
            trace_id=trace_id,
            parent_trace_id=parent_trace_id if parent_trace_id != trace_id else None,
        ):
            log_event(_LOGGER, "agent.return_decision.started")
            try:
                result = self.graph.invoke({"request": request})["result"]
            except Exception as exc:
                log_event(
                    _LOGGER,
                    "agent.return_decision.failed",
                    level=logging.ERROR,
                    exc_info=True,
                    error_type=exc.__class__.__name__,
                    duration_ms=round((perf_counter() - started) * 1000, 2),
                )
                raise
            log_event(
                _LOGGER,
                "agent.return_decision.completed",
                status=result.status,
                outcome=result.outcome,
                reason_codes=result.reason_codes,
                rule_set_version=result.rule_set_version,
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )
            return result

    def _evaluate(self, state: ReturnDecisionGraphState) -> dict[str, ReturnDecisionResult]:
        return {"result": self.agent.evaluate(state["request"])}
