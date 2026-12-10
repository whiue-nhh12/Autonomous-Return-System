"""Validate and sanitize all user-visible response text."""

from agent.guardrails import GuardrailAction, GuardrailResult, OutputGuardrail
from shared.state import AgentSharedState, OutputValidationState, StateTransition


def validate_output(
    state: dict, output_guardrail: OutputGuardrail | None = None
) -> dict[str, AgentSharedState]:
    shared = state["shared"]
    guardrail = output_guardrail or OutputGuardrail()
    checked: list[tuple[tuple[str, str | None], str]] = []
    if isinstance(shared.response.message, str) and shared.response.message:
        checked.append((("response", None), shared.response.message))
    if isinstance(shared.clarification.question, str) and shared.clarification.question:
        checked.append((("clarification", None), shared.clarification.question))
    for name, child in shared.orchestration.child_results.items():
        if isinstance(child.message, str) and child.message:
            checked.append((("child", name), child.message))

    validated_cache: dict[str, GuardrailResult] = {}
    results: list[tuple[tuple[str, str | None], GuardrailResult]] = []
    for target, text in checked:
        if text not in validated_cache:
            validated_cache[text] = guardrail.validate(text, language=shared.input.language)
        results.append((target, validated_cache[text]))
    categories = list(dict.fromkeys(category for _, result in results for category in result.categories))
    rule_ids = list(dict.fromkeys(rule_id for _, result in results for rule_id in result.rule_ids))
    blocked = [(target, result) for target, result in results if result.action is GuardrailAction.BLOCK]
    redacted = [(target, result) for target, result in results if result.action is GuardrailAction.REDACT]

    if blocked:
        fallback = next(
            (result.refusal_message or result.sanitized_text for _, result in blocked
             if result.refusal_message or result.sanitized_text),
            "Xin lỗi, tôi không thể cung cấp nội dung này."
            if not shared.input.language.casefold().startswith("en")
            else "I can't provide that content.",
        )
        shared.response.message = fallback
        shared.response.status = "ready"
        for (kind, name), _ in blocked:
            if kind == "child" and name is not None and name in shared.orchestration.child_results:
                shared.orchestration.child_results[name].message = fallback
        for (kind, name), result in redacted:
            if kind == "child" and name is not None and name in shared.orchestration.child_results:
                shared.orchestration.child_results[name].message = result.sanitized_text
        shared.clarification.needed = False
        shared.clarification.awaiting_user = False
        shared.clarification.question = None
        shared.output_validation = OutputValidationState(
            status="blocked", action="block", categories=categories, rule_ids=rule_ids
        )
        shared.orchestration.status = "blocked"
        shared.transitions.append(StateTransition(
            component="validate_output", to_status="blocked", detail=",".join(categories) or None
        ))
    elif redacted:
        for (kind, name), result in redacted:
            if kind == "response":
                shared.response.message = result.sanitized_text
            elif kind == "clarification":
                shared.clarification.question = result.sanitized_text
            elif kind == "child" and name is not None and name in shared.orchestration.child_results:
                shared.orchestration.child_results[name].message = result.sanitized_text
        shared.output_validation = OutputValidationState(
            status="redacted", action="redact", categories=categories, rule_ids=rule_ids
        )
        shared.transitions.append(StateTransition(
            component="validate_output", to_status="redacted", detail=",".join(categories) or None
        ))
    else:
        shared.output_validation = OutputValidationState(status="valid", action="allow")
        shared.transitions.append(StateTransition(component="validate_output", to_status="valid"))
    return {"shared": shared}
