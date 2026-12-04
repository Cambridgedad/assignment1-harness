"""Ordered tool registration, JSON Schema validation, and safe dispatch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from jsonschema.validators import validator_for

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._validators = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name!r}")
            # Own the metadata while keeping the original callable and its state.
            spec = replace(tool, parameters=deepcopy(tool.parameters))
            validator_class = validator_for(spec.parameters)
            validator_class.check_schema(spec.parameters)
            self._tools[spec.name] = spec
            self._validators[spec.name] = validator_class(spec.parameters)

    def schemas(self) -> list[dict]:
        """Export descriptions in registration order without exposing functions."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": deepcopy(tool.parameters),
            }
            for tool in self._tools.values()
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        """Check a call without executing it or changing its arguments."""
        if not isinstance(name, str) or name not in self._tools:
            return ToolResult("unknown_tool", f"Unknown tool: {name!r}")
        if not isinstance(args, dict) or any(not isinstance(key, str) for key in args):
            return ToolResult("invalid_args", "Arguments must be an object with string keys.")
        try:
            error = next(self._validators[name].iter_errors(args), None)
            if error is not None:
                path = ".".join(str(part) for part in error.absolute_path) or "arguments"
                return ToolResult("invalid_args", f"{path}: {error.message}")
        except Exception as exc:
            return ToolResult("invalid_args", f"Argument validation failed: {exc}")
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        """Validate first, then invoke once and contain ordinary tool errors."""
        error = self.validate(name, args)
        if error is not None:
            return error
        try:
            value = self._tools[name].fn(**args)
            return ToolResult("ok", str(value))
        except Exception as exc:
            return ToolResult("tool_error", f"{type(exc).__name__}: {exc}")
