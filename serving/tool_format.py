"""
The single source of truth for the tool-calling task's prompt/output contract.

Lives in serving/ so it ships inside the Docker image, but data/generate_data.py
and eval/run_eval.py import it too (via sys.path) — so the exact same system
message and the exact same output parsing are used for training data, eval, and
serving. If this file and the training data ever disagreed, the model would be
evaluated/served on a format it wasn't trained on; keeping one copy prevents that.

Contract — the assistant always emits ONE JSON object, one of three shapes:
    {"tool_call": {"name": <str>, "arguments": {<k>: <v>, ...}}}   # call a tool
    {"tool_call": null, "response": <str>}                          # answer directly
    {"tool_call": null, "clarify": <str>}                           # ask for a missing arg
"""

import json
from typing import Any

SYSTEM_TEMPLATE = """You are a function-calling assistant. You are given a set of available tools. \
Respond to the user's message with a SINGLE JSON object and NOTHING else, in exactly one of these forms:

1. Call a tool:      {{"tool_call": {{"name": "<tool name>", "arguments": {{"<arg>": <value>, ...}}}}}}
2. Answer directly:  {{"tool_call": null, "response": "<answer>"}}
3. Ask for missing info: {{"tool_call": null, "clarify": "<question>"}}

Rules:
- Call a tool ONLY when the request needs one AND every required argument is present in the message.
- If a required argument is missing, use form 3 to ask for it. NEVER invent or guess argument values.
- If no available tool fits the request (general knowledge, chit-chat, out of scope), use form 2.
- Choose the single most appropriate tool from the list below.

Available tools (JSON):
{tools}"""


def build_system_message(tools: list[dict]) -> str:
    """Render the system prompt that carries the available-tool inventory."""
    return SYSTEM_TEMPLATE.format(tools=json.dumps(tools, ensure_ascii=False, indent=2))


def build_messages(tools: list[dict], query: str) -> list[dict]:
    """The chat-message list used for SFT targets, eval, and serving alike."""
    return [
        {"role": "system", "content": build_system_message(tools)},
        {"role": "user", "content": query},
    ]


def action_to_str(action: dict) -> str:
    """Serialize a gold/predicted action to the exact assistant-turn string."""
    return json.dumps(action, ensure_ascii=False)


def parse_action(text: str) -> dict | None:
    """
    Parse a model's raw output into a normalized action dict, or None if it isn't
    valid against the contract. Tolerant of code fences and surrounding prose so a
    slightly-messy generation still scores as the action it intended.
    """
    text = (text or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "tool_call" not in obj:
        return None
    tc = obj["tool_call"]
    if tc is None:
        # direct answer or clarify
        if "clarify" in obj:
            return {"type": "clarify", "clarify": str(obj.get("clarify", ""))}
        return {"type": "answer", "response": str(obj.get("response", ""))}
    if isinstance(tc, dict) and "name" in tc:
        args = tc.get("arguments", {})
        return {"type": "call", "name": str(tc["name"]), "arguments": args if isinstance(args, dict) else {}}
    return None


def action_type(gold: dict) -> str:
    """The ground-truth action type: 'call' | 'answer' | 'clarify'."""
    tc = gold.get("tool_call")
    if tc is None:
        return "clarify" if "clarify" in gold else "answer"
    return "call"


def normalize_gold(gold: dict) -> dict:
    """Put a gold action into the same normalized shape parse_action() returns."""
    t = action_type(gold)
    if t == "call":
        tc = gold["tool_call"]
        return {"type": "call", "name": tc["name"], "arguments": tc.get("arguments", {})}
    if t == "clarify":
        return {"type": "clarify", "clarify": gold.get("clarify", "")}
    return {"type": "answer", "response": gold.get("response", "")}


def _stringify(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


def arg_prf(pred_args: dict, gold_args: dict) -> tuple[float, float, float]:
    """Precision/recall/F1 over (key, value) argument pairs — used only for correct-tool calls."""
    pred = {k: _stringify(v) for k, v in (pred_args or {}).items()}
    gold = {k: _stringify(v) for k, v in (gold_args or {}).items()}
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = sum(1 for k, v in pred.items() if gold.get(k) == v)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1
