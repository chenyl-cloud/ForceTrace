"""Validate external data using the shared v1.0 contracts. Keep invalid payloads private."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"


class Invalid(ValueError):
    """No caller-provided secrets or payloads in validation errors."""


def load(name):
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


TOOLS = load("tools.json")
SCHEMAS = {item["function"]["name"]: item["function"]["parameters"] for item in TOOLS}
SCHEMAS.update(result=load("tool_result.schema.json"), answer=load("answer.schema.json"))
VALIDATORS = {name: Draft202012Validator(schema) for name, schema in SCHEMAS.items()}
NAMES = frozenset(t["function"]["name"] for t in TOOLS)


def check(name: str, obj: dict) -> None:
    if name not in VALIDATORS or not VALIDATORS[name].is_valid(obj):
        raise Invalid("结构不符合协议")
    # JSON Schema treats integral floats as integers. Disallow them and trailing newlines.
    if name in NAMES and any(isinstance(v, str) and v.strip() != v for v in obj.values()):
        raise Invalid("参数包含额外空白")
    if name == "read_window" and type(obj["points"]) is not int:
        raise Invalid("采样点数必须是整数")
    try:
        json.dumps(obj, allow_nan=False)
    except (ValueError, TypeError) as err:
        raise Invalid("非法数值") from err
