# Aligned assistant: QLoRA SFT → DPO → evaluated → served

An end-to-end LLM alignment pipeline for **function-calling / tool-use decisions**:
given a user query and a set of available tools, the model must call the right
tool with valid arguments, answer directly when no tool fits, or **ask instead of
inventing a missing argument**. QLoRA supervised fine-tuning, DPO preference
alignment on top of the SFT adapter, a **programmatic** evaluation harness
comparing base vs SFT vs SFT+DPO, and a containerized FastAPI inference service.

The alignment targets the three failure modes that break real agents:
**over-triggering** (calling a tool when it shouldn't), **argument hallucination**
(inventing values the user never gave), and **under-triggering** (answering from
memory when a tool was needed).

> **Two builds from one repo.** The training configs default to a **0.5B** model
> for a fast local dry-run on a 16 GB Mac (plain LoRA, no 4-bit). The `*_gpu.yaml`
> configs + `KAGGLE.md` run the **real 7B QLoRA 4-bit** build on a free Kaggle T4.
>
> **Data is grounded-synthetic.** `data/generate_data.py` constructs each example
> programmatically (so the label is exact), using an LLM gateway only to phrase the
> user query; DPO "rejected" completions are deterministic perturbations of the
> gold, so every preference pair has an unambiguous winner and needs no judge.

## Why this project

The training recipes are borrowed, not reinvented. The engineering judgment is in
**how the data is built** (grounded-synthetic with exact labels, from a curated
tool registry — see `data/tools_registry.py`), **how the DPO pairs are constructed**
(deterministic perturbations targeting the real agent failure modes), and **how it's
evaluated** (objective, programmatic metrics — not an LLM judge). The README leads
with the eval table because that's what proves each stage helped.

## Results

*(Fill in after running `eval/run_eval.py`. ↑ = higher better, ↓ = lower better.)*

| Stage      | Action acc ↑ | Tool-select ↑ | Arg-F1 ↑ | Over-trig ↓ | Under-trig ↓ | Fabrication ↓ | Invalid-JSON ↓ |
|------------|--------------|---------------|----------|-------------|--------------|---------------|----------------|
| Base model |              |               |          |             |              |               |                |
| SFT only   |              |               |          |             |              |               |                |
| SFT + DPO  |              |               |          |             |              |               |                |

The story to expect: **SFT** buys format + basic tool selection (big jump over
base); **DPO** is where the alignment shows — it should visibly cut over-trigger,
under-trigger, and **fabrication** rates on top of the SFT model.

## Architecture

```
data/           tools_registry.py (curated tools) + generate_data.py + datasets
training/       QLoRA SFT + DPO scripts and configs
                (training scripts and `alignment/` helper package adapted from
                 Hugging Face's alignment-handbook, Apache 2.0 - see credits)
eval/           run_eval.py — programmatic base/SFT/SFT+DPO comparison
serving/        FastAPI service + tool_format.py (the shared prompt/output
                contract, imported by data/ and eval/ so it can't drift)
```

## Pipeline

1. **Data prep** — `cd data && python generate_data.py --sft 400 --dpo 300 --eval 60`
   (needs `LLM_BASE_URL` + `LLM_API_KEY` for the gateway). See the per-folder READMEs.
2. **QLoRA SFT** — `cd training && accelerate launch --config_file accelerate_configs/kaggle.yaml train_sft.py --config config_sft_gpu.yaml`
3. **Merge** — `python merge_adapter.py --base_model <7B> --adapter <sft out> --out <merged>` (required — DPO loads a full model, not a bare adapter; see `KAGGLE.md`)
4. **DPO on the merged SFT model** — `train_dpo.py --config config_dpo_gpu.yaml`
5. **Evaluate** — `cd eval && python run_eval.py --eval_prompts ../data/eval/prompts.jsonl --base_model <model> --sft_adapter <sft out> --dpo_adapter <dpo out>`
6. **Serve** — `docker build -t aligned-assistant . && docker run -p 8000:8000 aligned-assistant`, then
   `POST /generate {"query": "...", "tools": [ {"name": ..., "description": ..., "parameters": [...]} ]}`
   → `{"action": {"type": "call"|"answer"|"clarify", ...}, "raw": ...}`

The 7B build runs on a free Kaggle T4 — full runbook in `KAGGLE.md`. Swap the
`*_gpu.yaml` configs for `config_sft.yaml` / `config_dpo.yaml` for a 0.5B local dry-run.

## Design decisions worth knowing for a walkthrough

- **QLoRA over full fine-tuning**: fits training on a single consumer/Colab-class
  GPU with negligible quality tradeoff for a narrow task.
- **DPO over full RLHF/PPO**: no reward model or RL infrastructure to maintain;
  works directly off preference pairs, more stable to train, standard choice
  for this scale of project.
- **Single shared adapter across SFT→DPO** rather than merging-then-adding a
  second adapter: avoids a lossy merge step on a quantized base model (see
  `data/dpo/README.md` for the reasoning).
- **Model loaded once at FastAPI startup**, not per-request — the difference
  between a serving layer and a notebook wrapped in decorators.

## Credits

Training scripts (`training/train_sft.py`, `training/train_dpo.py`) and the
`training/alignment/` helper package are adapted from Hugging Face's
[alignment-handbook](https://github.com/huggingface/alignment-handbook)
(Apache 2.0). Dataset, preference-pair generation, evaluation rubric, and
serving layer are original to this project.
