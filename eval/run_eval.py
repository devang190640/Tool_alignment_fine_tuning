"""
Programmatic evaluation: base vs SFT-only vs SFT+DPO on the tool-calling task.

Because every eval example carries an EXACT gold action (see data/generate_data.py),
we don't need an LLM judge — we parse the model's JSON output and compute objective
metrics. That's the artifact that makes the resume claim defensible:

  action_accuracy   - overall: right action type, and right tool name when calling
  tool_selection    - on 'call' cases: picked the correct tool among the distractors
  arg_f1            - on correctly-selected calls: argument (key,value) F1 vs gold
  over_trigger      - on 'answer' cases: WRONGLY called a tool (lower is better)
  under_trigger     - on 'call' cases: WRONGLY didn't call (lower is better)
  fabrication       - on 'clarify' cases: invented the missing arg & called (lower is better)
  invalid_json      - output didn't parse to the contract (lower is better)

The over_trigger / under_trigger / fabrication rates are the ones DPO should move.

Usage:
    python run_eval.py \
        --eval_prompts ../data/eval/prompts.jsonl \
        --base_model Qwen/Qwen2.5-7B-Instruct \
        --sft_adapter ../checkpoints/sft-qlora \
        --dpo_adapter ../checkpoints/dpo-qlora \
        --out eval_report.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent / "serving"))  # share ONE contract
import tool_format as tf  # noqa: E402


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_path: str, adapter_path: str | None):
    """One model (+ optional adapter). 4-bit on CUDA so a 7B fits a 16 GB T4 and to
    match training/serving; loaded one at a time (see main) so we never hold three."""
    device = _pick_device()
    quant_config = None
    if device == "cuda":
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        device_map="auto" if quant_config is not None else None,
    )
    if quant_config is None:
        model = model.to(device)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
        if quant_config is None:
            model = model.to(device)
    model.eval()
    return model, tokenizer


def free_model(model) -> None:
    import gc

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def generate(model, tokenizer, messages: list[dict], max_new_tokens: int = 256) -> str:
    """Greedy decode (deterministic) so the base/SFT/DPO comparison isn't sampling noise."""
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True)


def score_checkpoint(examples: list[dict], model_path: str, adapter_path: str | None) -> dict:
    model, tokenizer = load_model(model_path, adapter_path)
    m = {k: 0 for k in ["n", "n_call", "n_answer", "n_clarify", "correct", "tool_ok",
                        "over", "under", "fab", "invalid"]}
    arg_f1_sum, arg_f1_n = 0.0, 0
    samples = []
    try:
        for ex in examples:
            gold = tf.normalize_gold(ex["gold"])
            gtype = gold["type"]
            raw = generate(model, tokenizer, tf.build_messages(ex["tools"], ex["query"]))
            pred = tf.parse_action(raw)
            m["n"] += 1
            m[f"n_{gtype}"] += 1
            is_call = pred is not None and pred["type"] == "call"

            if pred is None:
                m["invalid"] += 1
            elif pred["type"] == gtype and (gtype != "call" or pred["name"] == gold["name"]):
                m["correct"] += 1

            if gtype == "call":
                if is_call and pred["name"] == gold["name"]:
                    m["tool_ok"] += 1
                    _, _, f1 = tf.arg_prf(pred["arguments"], gold["arguments"])
                    arg_f1_sum += f1
                    arg_f1_n += 1
                if pred is not None and not is_call:
                    m["under"] += 1
            elif gtype == "answer" and is_call:
                m["over"] += 1
            elif gtype == "clarify" and is_call:
                m["fab"] += 1

            if len(samples) < 8:
                samples.append({"query": ex["query"], "gold": gold, "raw": raw[:300]})
    finally:
        free_model(model)

    def rate(x, d):
        return round(x / d, 3) if d else None

    return {
        "model_path": model_path, "adapter_path": adapter_path, "n": m["n"],
        "action_accuracy": rate(m["correct"], m["n"]),
        "tool_selection": rate(m["tool_ok"], m["n_call"]),
        "arg_f1": round(arg_f1_sum / arg_f1_n, 3) if arg_f1_n else None,
        "over_trigger": rate(m["over"], m["n_answer"]),
        "under_trigger": rate(m["under"], m["n_call"]),
        "fabrication": rate(m["fab"], m["n_clarify"]),
        "invalid_json": rate(m["invalid"], m["n"]),
        "counts": {k: m[k] for k in ["n_call", "n_answer", "n_clarify"]},
        "samples": samples,
    }


COLS = ["action_accuracy", "tool_selection", "arg_f1", "over_trigger", "under_trigger", "fabrication", "invalid_json"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_prompts", required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--sft_adapter", required=True)
    parser.add_argument("--dpo_adapter", required=True)
    parser.add_argument("--out", default="eval_report.json")
    args = parser.parse_args()

    examples = load_jsonl(args.eval_prompts)
    report = {
        "base": score_checkpoint(examples, args.base_model, None),
        "sft_only": score_checkpoint(examples, args.base_model, args.sft_adapter),
        "sft_plus_dpo": score_checkpoint(examples, args.base_model, args.dpo_adapter),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))

    print("\n=== Comparison (higher better, except *_trigger / fabrication / invalid_json) ===")
    print(f"{'stage':<15}" + "".join(f"{c:<16}" for c in COLS))
    for stage, r in report.items():
        print(f"{stage:<15}" + "".join(f"{str(r[c]):<16}" for c in COLS))
    print(f"\nFull report -> {args.out}")


if __name__ == "__main__":
    main()
