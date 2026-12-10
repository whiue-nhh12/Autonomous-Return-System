"""Validate request state before intent routing."""

from typing import Literal

from agent.guardrails import GuardrailAction, InputGuardrail
from shared.state import (
    AgentSharedState,
    InputValidationState,
    RequestInput,
    StateTransition,
)


def validate_request(
    state: dict, input_guardrail: InputGuardrail | None = None
) -> dict[str, AgentSharedState]:
    shared = state["shared"]
    shared.input = RequestInput.model_validate(shared.input.model_dump())
    guardrail = input_guardrail or InputGuardrail()
    result = guardrail.validate(
        shared.input.message,
        language=shared.input.language,
        prior_messages=shared.context.prior_messages,
    )
    if not result.allowed or result.action is GuardrailAction.BLOCK:
        shared.input_validation = InputValidationState(
            status="invalid",
            action="block",
            errors=result.categories,
            categories=result.categories,
            rule_ids=result.rule_ids,
        )
        shared.orchestration.status = "blocked"
        shared.clarification.needed = False
        shared.clarification.awaiting_user = False
        shared.clarification.question = None
        shared.response.status = "ready"
        shared.response.message = result.refusal_message or result.sanitized_text
        shared.transitions.append(
            StateTransition(
                component="validate_request",
                to_status="blocked",
                detail=",".join(result.categories) or None,
            )
        )
    else:
        shared.input_validation = InputValidationState(status="valid", action="allow")
        shared.transitions.append(StateTransition(component="validate_request", to_status="valid"))
    return {"shared": shared}


def route_after_validation(state: dict) -> Literal["valid", "blocked"]:
    return "blocked" if state["shared"].input_validation.action == "block" else "valid"
