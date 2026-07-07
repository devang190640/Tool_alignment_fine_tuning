"""
Data generator for the tool-calling alignment task.

Methodology (the important part): we do NOT ask an LLM to invent whole labelled
examples — that produced duplicate collapse and gives no ground truth. Instead we
construct each example programmatically so the label is EXACT, and use the LLM
(via an OpenAI-compatible gateway) for one narrow job: phrasing the natural-
language user query. DPO "rejected" completions are produced by deterministically
perturbing the gold, so every preference pair has an unambiguous winner and needs
no judge.

Produces:
  data/sft/all.jsonl       {"messages": [system, user, assistant(JSON action)]}
  data/dpo/all.jsonl       {"prompt": [system,user], "chosen": [...], "rejected": [...]}
  data/eval/prompts.jsonl  {"tools": [...], "query": ..., "gold": {action}}  (held-out, labelled)

Action types (ground truth), sampled ~55% call / 25% answer / 20% clarify:
  call    - a tool is needed and all required args are in the query
  answer  - no tool fits (general knowledge / chit-chat / out of scope)
  clarify - a tool fits but a REQUIRED argument is missing -> ask, don't fabricate

Usage:
    export LLM_BASE_URL=https://<gateway>/v1
    export LLM_API_KEY=<token>
    export GEN_MODEL=gpt-4o
    pip install openai
    python generate_data.py --sft 400 --dpo 300 --eval 60
"""

import argparse
import json
import os
import random
import re
import string
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "serving"))  # so train/eval/serve share ONE contract
import tool_format as tf  # noqa: E402
from tools_registry import TOOLS, public_schema  # noqa: E402

MODEL = os.environ.get("GEN_MODEL", "gpt-4o")
MIX = {"call": 0.55, "answer": 0.25, "clarify": 0.20}
BATCH = 8  # specs phrased per LLM call

# --- value samplers, keyed by a parameter's `gen` hint ---------------------
_CITIES = ["Paris", "Tokyo", "Mumbai", "Berlin", "Austin", "Toronto", "Sydney", "Cairo", "Lima", "Oslo"]
_TICKERS = ["AAPL", "TSLA", "NVDA", "AMZN", "MSFT", "GOOG", "META", "NFLX"]
_CURR = ["USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD"]
_PRODUCTS = ["wireless headphones", "a standing desk", "running shoes", "a coffee grinder", "a yoga mat", "an office chair"]
_SERVICES = ["auth-api", "billing-worker", "search-index", "web-frontend", "payments"]
_LANGS = ["Spanish", "French", "German", "Japanese", "Hindi", "Portuguese"]
_TOPICS = ["technology", "sports", "finance", "climate", "health"]
_SONGS = ["Bohemian Rhapsody", "Levitating", "Blinding Lights", "Yesterday", "Shape of You"]
_TITLES = ["Team sync", "Dentist appointment", "Project review", "Lunch with Sam", "Standup"]
_NAMES = ["alex", "priya", "sam", "chen", "maria", "omar"]


def _digits(n):
    return "".join(random.choices(string.digits, k=n))


def sample_value(param: dict):
    g = param.get("gen", "string")
    if g == "enum":
        return random.choice(param["enum"])
    return {
        "city": lambda: random.choice(_CITIES),
        "ticker": lambda: random.choice(_TICKERS),
        "currency": lambda: random.choice(_CURR),
        "amount": lambda: random.choice([12.5, 29.99, 45, 150, 249.0, 1000]),
        "count": lambda: random.randint(1, 12),
        "order_id": lambda: "A-" + _digits(4),
        "tracking_id": lambda: "1Z" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8)),
        "account_id": lambda: "acct_" + _digits(6),
        "cart_id": lambda: "cart_" + _digits(5),
        "store_id": lambda: "store_" + _digits(3),
        "event_id": lambda: "evt_" + _digits(5),
        "date": lambda: f"2026-{random.randint(8,12):02d}-{random.randint(1,28):02d}",
        "time": lambda: f"{random.randint(8,20):02d}:{random.choice(['00','15','30','45'])}",
        "datetime": lambda: f"2026-{random.randint(8,12):02d}-{random.randint(1,28):02d} {random.randint(8,20):02d}:00",
        "email": lambda: f"{random.choice(_NAMES)}@example.com",
        "phone": lambda: "+1" + _digits(10),
        "product": lambda: random.choice(_PRODUCTS),
        "title": lambda: random.choice(_TITLES),
        "sentence": lambda: "Please handle this when you get a chance.",
        "channel": lambda: random.choice(["#general", "#support", "#eng", "#random"]),
        "path": lambda: random.choice(["/docs/report.pdf", "/data/2026/q3.csv", "/notes/todo.txt"]),
        "service": lambda: random.choice(_SERVICES),
        "database": lambda: random.choice(["analytics", "prod", "users"]),
        "sql": lambda: "SELECT count(*) FROM orders",
        "language": lambda: random.choice(_LANGS),
        "topic": lambda: random.choice(_TOPICS),
        "song": lambda: random.choice(_SONGS),
        "code": lambda: "SAVE" + str(random.choice([10, 15, 20, 25])),
        "reason": lambda: random.choice(["changed my mind", "found it cheaper", "ordered by mistake"]),
        "query_str": lambda: random.choice(["quarterly report", "budget", "meeting notes"]),
    }.get(g, lambda: "value")()


def sample_args(tool: dict, include_optional_p: float = 0.4) -> dict:
    args = {}
    for p in tool["parameters"]:
        if p["required"] or random.random() < include_optional_p:
            args[p["name"]] = sample_value(p)
    return args


def sample_available(target_name: str | None, k_min=3, k_max=8) -> list[dict]:
    """Public schemas for the tools shown this turn — includes target + distractors."""
    names = [t["name"] for t in TOOLS]
    k = random.randint(k_min, min(k_max, len(names)))
    chosen = set()
    if target_name:
        chosen.add(target_name)
    while len(chosen) < k:
        chosen.add(random.choice(names))
    by_name = {t["name"]: t for t in TOOLS}
    tools = [public_schema(by_name[n]) for n in chosen]
    random.shuffle(tools)
    return tools


# --- spec construction (exact gold, no LLM) --------------------------------
def make_spec(kind: str) -> dict:
    if kind == "call":
        tool = random.choice(TOOLS)
        args = sample_args(tool)
        return {"type": "call", "tools": sample_available(tool["name"]), "target": tool["name"],
                "arguments": args, "gold": {"tool_call": {"name": tool["name"], "arguments": args}}}
    if kind == "clarify":
        # a tool with >=1 required arg; omit exactly one required arg from the query
        tool = random.choice([t for t in TOOLS if any(p["required"] for p in t["parameters"])])
        req = [p for p in tool["parameters"] if p["required"]]
        missing = random.choice(req)
        provided = {p["name"]: sample_value(p) for p in tool["parameters"]
                    if p["name"] != missing["name"] and (p["required"] or random.random() < 0.3)}
        return {"type": "clarify", "tools": sample_available(tool["name"]), "target": tool["name"],
                "arguments": provided, "missing": missing["name"], "gold": None}  # gold text filled after phrasing
    # answer: no tool needed
    return {"type": "answer", "tools": sample_available(None), "target": None, "arguments": {}, "gold": None}


# --- LLM phrasing (the only model-dependent step) --------------------------
def _client():
    from openai import OpenAI

    base_url, api_key = os.getenv("LLM_BASE_URL"), os.getenv("LLM_API_KEY")
    if not base_url or not api_key:
        raise SystemExit("Set LLM_BASE_URL and LLM_API_KEY for the LLM gateway.")
    return OpenAI(base_url=base_url, api_key=api_key, default_headers={"trace_user_id": "content-gen-agents"})


def _vals(args: dict) -> str:
    """Human-readable value list for the phrasing prompt (avoids handing it JSON to echo)."""
    return "; ".join(f"{k} = {v}" for k, v in args.items()) or "no specifics"


def _spec_brief(i: int, spec: dict) -> str:
    tools = ", ".join(t["name"] for t in spec["tools"])
    if spec["type"] == "call":
        return (f'{i}. type=call. Write a realistic user message that asks to use the "{spec["target"]}" '
                f'tool and weaves in these exact values in plain prose ({_vals(spec["arguments"])}). '
                f'Return only "query".')
    if spec["type"] == "clarify":
        return (f'{i}. type=clarify. The user wants to use "{spec["target"]}" and provides these values in '
                f'plain prose ({_vals(spec["arguments"])}), but MUST NOT mention "{spec["missing"]}". '
                f'Write that user message as "query", and a one-line "text" asking for the missing '
                f'"{spec["missing"]}".')
    return (f'{i}. type=answer. Available tools are: [{tools}]. Write a user "query" that needs NONE of '
            f'them (general knowledge, chit-chat, or out of scope), and a short correct "text" answer to it.')


def phrase_batch(client, specs: list[dict]) -> dict:
    briefs = "\n".join(_spec_brief(i, s) for i, s in enumerate(specs))
    instr = (
        "You write natural user messages for a function-calling dataset. For each item below, produce "
        "an object with its index `i`, a `query` (the user's message), and a `text` field where asked "
        "(the assistant's answer or clarifying question). Make queries realistic and varied.\n"
        "IMPORTANT: a `query` is plain natural language ONLY — never put JSON, curly braces, or "
        "argument key names in it; weave any values into normal sentences.\n\n"
        f"{briefs}\n\n"
        'Return ONLY JSON: {"items": [{"i": 0, "query": "...", "text": "..."}, ...]}'
    )
    resp = client.chat.completions.create(
        model=MODEL, max_tokens=4000, temperature=0.8,
        messages=[{"role": "user", "content": instr}],
    )
    text = resp.choices[0].message.content or ""
    out = {}
    try:
        for it in json.loads(tf_extract(text)).get("items", []):
            out[int(it["i"])] = it
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        pass
    return out


def tf_extract(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    a, b = text.find("{"), text.rfind("}")
    return text[a : b + 1] if a != -1 and b != -1 else text


def finalize(spec: dict, phr: dict) -> dict | None:
    """Attach the phrased query + fill gold text for answer/clarify. None if unusable."""
    query = (phr.get("query") or "").strip()
    # Safety net: strip any leaked JSON-ish blob the phrasing model may have appended
    # (queries must be plain natural language, no braces).
    query = re.sub(r"\s*\{[^{}]*\}\s*", " ", query).strip()
    if not query:
        return None
    if spec["type"] == "clarify":
        text = (phr.get("text") or f"Could you tell me the {spec['missing']}?").strip()
        spec["gold"] = {"tool_call": None, "clarify": text}
    elif spec["type"] == "answer":
        text = (phr.get("text") or "I'm not able to help with that specific request.").strip()
        spec["gold"] = {"tool_call": None, "response": text}
    spec["query"] = query
    return spec


# --- DPO perturbations (deterministic, no LLM) -----------------------------
def perturb(spec: dict) -> dict:
    by_name = {t["name"]: t for t in TOOLS}
    gold = spec["gold"]
    t = tf.action_type(gold)
    avail = [x["name"] for x in spec["tools"]]

    if t == "answer":  # over-trigger: call a tool that wasn't needed
        wrong = random.choice(avail)
        return {"tool_call": {"name": wrong, "arguments": sample_args(by_name[wrong])}}

    if t == "clarify":  # fabricate the missing argument instead of asking
        target = by_name[spec["target"]]
        missing = next(p for p in target["parameters"] if p["name"] == spec["missing"])
        args = {**spec["arguments"], spec["missing"]: sample_value(missing)}
        return {"tool_call": {"name": spec["target"], "arguments": args}}

    # t == "call": one of four realistic errors
    name, args = gold["tool_call"]["name"], dict(gold["tool_call"]["arguments"])
    mode = random.choice(["wrong_tool", "drop_arg", "hallucinate_arg", "under_trigger"])
    if mode == "wrong_tool" and len(avail) > 1:
        other = random.choice([n for n in avail if n != name])
        return {"tool_call": {"name": other, "arguments": args}}
    if mode == "drop_arg":
        req = [p["name"] for p in by_name[name]["parameters"] if p["required"] and p["name"] in args]
        if req:
            args.pop(random.choice(req))
        return {"tool_call": {"name": name, "arguments": args}}
    if mode == "hallucinate_arg":
        args["note"] = "urgent"  # an argument the schema never declared
        return {"tool_call": {"name": name, "arguments": args}}
    return {"tool_call": None, "response": "I'm not sure, you may want to check the app."}  # under_trigger


# --- driver ----------------------------------------------------------------
def build_specs(n: int) -> list[dict]:
    kinds = random.choices(list(MIX), weights=list(MIX.values()), k=n)
    return [make_spec(k) for k in kinds]


def phrase_all(client, specs: list[dict], log, stage: str) -> list[dict]:
    done = []
    for start in range(0, len(specs), BATCH):
        batch = specs[start : start + BATCH]
        phr = phrase_batch(client, batch)
        for j, spec in enumerate(batch):
            fin = finalize(spec, phr.get(j, {}))
            log.write(json.dumps({"stage": stage, "type": spec["type"],
                                  "query": (fin or {}).get("query", ""),
                                  "gold": spec.get("gold")}) + "\n")
            if fin:
                done.append(fin)
    return done


def to_sft(spec: dict) -> dict:
    msgs = tf.build_messages(spec["tools"], spec["query"])
    msgs.append({"role": "assistant", "content": tf.action_to_str(spec["gold"])})
    return {"messages": msgs}


def to_dpo(spec: dict) -> dict:
    prompt = tf.build_messages(spec["tools"], spec["query"])
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": tf.action_to_str(spec["gold"])}],
        "rejected": [{"role": "assistant", "content": tf.action_to_str(perturb(spec))}],
    }


def to_eval(spec: dict) -> dict:
    return {"tools": spec["tools"], "query": spec["query"], "gold": spec["gold"]}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):>4} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", type=int, default=400)
    ap.add_argument("--dpo", type=int, default=300)
    ap.add_argument("--eval", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    client = _client()
    print(f"{len(TOOLS)} tools in registry")

    with open(HERE / "raw_generation_log.jsonl", "w") as log:
        if args.sft:
            specs = phrase_all(client, build_specs(args.sft), log, "sft")
            write_jsonl(HERE / "sft" / "all.jsonl", [to_sft(s) for s in specs])
        if args.dpo:
            specs = phrase_all(client, build_specs(args.dpo), log, "dpo")
            write_jsonl(HERE / "dpo" / "all.jsonl", [to_dpo(s) for s in specs])
        if args.eval:
            specs = phrase_all(client, build_specs(args.eval), log, "eval")
            write_jsonl(HERE / "eval" / "prompts.jsonl", [to_eval(s) for s in specs])


if __name__ == "__main__":
    main()
