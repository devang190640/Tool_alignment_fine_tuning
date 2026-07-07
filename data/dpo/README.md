# DPO preference-pair format (tool-calling)

`all.jsonl` — one JSON object per line, **conversational** DPO (message lists, so
the system prompt with the tool inventory is included and templated the same way
as SFT). `config_dpo*.yaml`'s `test_split_size: 0.1` auto-splits at load time.

```json
{
  "prompt":   [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
  "chosen":   [{"role": "assistant", "content": "<gold JSON action>"}],
  "rejected": [{"role": "assistant", "content": "<a worse JSON action>"}]
}
```

## How pairs are made — deterministic, no judge

`chosen` is the exact gold action. `rejected` is a **programmatic perturbation** of
that gold, so every pair has an unambiguous winner (no LLM labelling, no near-
duplicate noise). One realistic error per pair:

| Gold type | Rejected = |
|-----------|------------|
| call      | wrong tool · dropped required arg · **hallucinated** arg · didn't call (under-trigger) |
| answer    | called a tool that wasn't needed (**over-trigger**) |
| clarify   | invented the missing arg and called anyway (**fabrication**) |

The clarify→fabrication pair is the alignment thesis of the project: *ask when a
required value is missing, don't invent it.* Keep DPO prompts disjoint from
`../eval/prompts.jsonl` (they're generated in separate passes, so they are).
