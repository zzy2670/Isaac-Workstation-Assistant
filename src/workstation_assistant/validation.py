"""Strict validation of the small JSON schema subset used by dialogue decisions."""

import math


def validate_decision(value, schema):
    """Return value if valid; raise ValueError for an invalid or unsupported schema."""

    def check(item, spec, path):
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: invalid schema")
        kind = spec.get("type")
        checks = {
            "object": lambda x: isinstance(x, dict),
            "array": lambda x: isinstance(x, list),
            "string": lambda x: isinstance(x, str),
            "boolean": lambda x: type(x) is bool,
            "integer": lambda x: type(x) is int,
            "number": lambda x: type(x) in (int, float) and math.isfinite(x),
            "null": lambda x: x is None,
        }
        if kind not in checks:
            raise ValueError(f"{path}: unsupported schema type {kind!r}")
        if not checks[kind](item):
            raise ValueError(f"{path}: expected {kind}")
        if "enum" in spec and not any(
            type(item) is type(v) and item == v for v in spec["enum"]
        ):
            raise ValueError(f"{path}: value outside enum")
        if kind == "object":
            properties = spec.get("properties", {})
            required = spec.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                raise ValueError(f"{path}: invalid object schema")
            missing = [key for key in required if key not in item]
            if missing:
                raise ValueError(f"{path}: missing required keys {missing!r}")
            extras = set(item) - set(properties)
            if extras and spec.get("additionalProperties", True) is False:
                raise ValueError(f"{path}: unexpected keys {sorted(extras)!r}")
            for key in item.keys() & properties.keys():
                check(item[key], properties[key], path + "." + key)
        elif kind == "array" and "items" in spec:
            for index, child in enumerate(item):
                check(child, spec["items"], f"{path}[{index}]")

    check(value, schema, "$")
    return value
