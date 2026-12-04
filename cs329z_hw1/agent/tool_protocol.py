"""Text tool-call protocol shared by prompts, model replies, and fixtures."""

from __future__ import annotations

import json

from cs329z_hw1.types import ParsedResponse, ToolCall


START = "TOOL_CALL:"


def render_tools(schemas: list[dict]) -> str:
    """Describe the supplied tools and the exact format understood below."""
    return (
        "This application uses a custom plain-text protocol. Native function calling "
        "is NOT enabled. Output the literal text format below in your normal reply; "
        "never use DSML, invoke/parameter tags, or a provider-specific tool format.\n\n"
        "Available tools are described by the JSON schemas below. Select the tool "
        "that fulfills the user's request and use its exact name and parameter names. "
        "Respect required fields, types, enum values, and other schema constraints. "
        "Do not invent tools or extra parameters. Preserve requested text exactly.\n\n"
        "To call a tool, optionally write a short explanation, then exactly one block:\n"
        f'{START} {{"name":"TOOL_NAME","args":{{"PARAMETER":"VALUE"}}}}\n'
        "There is no closing tag: the complete JSON object ends the call.\n"
        "The block must contain valid JSON: double-quoted strings, numeric values "
        "for numbers, and true/false/null for JSON literals. Escape quotes, backslashes "
        "and newlines inside strings. Use an empty args object for a tool with no "
        "arguments. Do not wrap the block in Markdown fences. Call at most one tool "
        "per reply and wait for its result before claiming success. If no tool is "
        "needed, reply in plain text without a tool-call block.\n\n"
        "Tool schemas:\n" + json.dumps(schemas, ensure_ascii=False, indent=2)
    )


def format_tool_call(text: str, call: ToolCall) -> str:
    payload = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False)
    block = START + " " + payload
    return text.strip() + "\n" + block if text.strip() else block


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Not a JSON value: {value}")


def parse_response(text: str) -> ParsedResponse:
    """Decode one complete JSON object, preserving calls quoted in arguments."""
    start = text.find(START)
    if start < 0:
        return ParsedResponse(text=text.strip())

    def malformed(message: str) -> ParsedResponse:
        return ParsedResponse(text=text.strip(), error=message)

    try:
        payload_start = start + len(START)
        while payload_start < len(text) and text[payload_start].isspace():
            payload_start += 1
        decoder = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        payload, end = decoder.raw_decode(text, payload_start)
        # Calls quoted inside JSON strings have already been consumed by raw_decode.
        if START in text[end:]:
            return malformed("Only one tool call is allowed per reply.")
        if not isinstance(payload, dict) or set(payload) != {"name", "args"}:
            return malformed("A tool call must contain exactly name and args.")
        if not isinstance(payload["name"], str) or not payload["name"].strip():
            return malformed("Tool name must be a non-empty string.")
        if not isinstance(payload["args"], dict):
            return malformed("Tool arguments must be a JSON object.")
        return ParsedResponse(
            text=(text[:start] + text[end:]).strip(),
            tool_call=ToolCall(name=payload["name"], args=payload["args"]),
        )
    except (ValueError, RecursionError) as exc:
        return malformed(f"Invalid or incomplete tool-call JSON: {exc}")
