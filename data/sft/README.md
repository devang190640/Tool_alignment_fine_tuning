# SFT data format (tool-calling)

`all.jsonl` — one JSON object per line, chat-message format. `config_sft*.yaml`'s
`test_split_size: 0.1` auto-splits into train/test at load time.

```json
{"messages": [
  {"role": "system", "content": "<function-calling instructions + available tools JSON>"},
  {"role": "user", "content": "<the user query>"},
  {"role": "assistant", "content": "<a single JSON action>"}
]}
```

The assistant content is exactly one of the three contract shapes (see
`serving/tool_format.py`):

```
{"tool_call": {"name": "issue_refund", "arguments": {"order_id": "A-4471", "amount": 30}}}
{"tool_call": null, "response": "The capital of France is Paris."}
{"tool_call": null, "clarify": "What's the order ID you'd like refunded?"}
```

## How it's generated

`../generate_data.py` builds each example **programmatically** (exact gold label),
then uses the LLM gateway only to phrase the natural-language `query`. The tool
inventory is the hand-curated `../tools_registry.py` — diversity comes from
combining tools + sampled scenarios, not from free-form LLM generation. Action
types are sampled ~55% call / 25% answer / 20% clarify, with 3–8 tools shown per
turn (one correct, the rest distractors).
