# Running the 7B QLoRA pipeline on Kaggle (free T4)

The full SFT → merge → DPO → eval chain fits in **one Kaggle session** (well under
the 12h limit) on a single free T4. Kaggle gives **30 GPU-hours/week**, which is
plenty for several full runs.

## 0. One-time Kaggle setup
1. Create a new **Notebook** (not a Script).
2. Right sidebar → **Settings**:
   - **Accelerator: GPU T4 x2** (we only use one; the second is a bonus).
   - **Internet: On**  ← required for `pip install` and downloading the model.
3. Verify phone (Kaggle requires it to unlock GPU + internet).

## Why these settings matter (the two gotchas)
- **fp16, never bf16.** T4/P100 are pre-Ampere and don't support bfloat16. The
  `*_gpu.yaml` configs and `accelerate_configs/kaggle.yaml` all use fp16.
- **SFT → DPO needs a MERGE step.** `train_dpo.py` loads a *full* model, not a
  bare adapter dir, so we merge the SFT adapter into fp16 first (`merge_adapter.py`).

---

## Cell 1 — get the code + install deps
```python
# Option A: clone from your GitHub (push the repo there first)
!git clone https://github.com/<you>/aligned-assistant.git /kaggle/working/aligned-assistant
# Option B: upload the folder as a Kaggle Dataset and copy it:
# !cp -r /kaggle/input/aligned-assistant /kaggle/working/aligned-assistant

%cd /kaggle/working/aligned-assistant/training
# requirements.txt PINS transformers<4.56 / datasets<4 on purpose — Kaggle images
# ship a newer transformers that breaks trl 0.21's DPOTrainer import. Let the
# pinned versions win (they may downgrade Kaggle's preinstalled transformers).
!pip install -q -r requirements.txt
!pip install -q "bitsandbytes>=0.43"   # CUDA-only; commented out in requirements.txt
```
> After this cell, do **Run → Restart & clear cell outputs** once if transformers
> was downgraded, so the new version is the one imported — then continue from Cell 2.

## Cell 2 — env + keep the big HF cache off the small /kaggle/working disk
```python
import os
os.environ["HF_HOME"] = "/kaggle/temp/hf"          # model cache -> roomy ephemeral disk
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Qwen2.5-7B-Instruct is a public (non-gated) model — no HF token needed.
```

## Cell 3 — SFT (adapter saved to /kaggle/working, so it persists as output)
```python
!accelerate launch --config_file accelerate_configs/kaggle.yaml \
    train_sft.py --config config_sft_gpu.yaml
```

## Cell 4 — merge the SFT adapter into an fp16 model (on CPU, keeps VRAM free)
```python
!python merge_adapter.py \
    --base_model Qwen/Qwen2.5-7B-Instruct \
    --adapter /kaggle/working/checkpoints/sft-qlora \
    --out /kaggle/temp/sft-merged
```
> `/kaggle/temp` is ephemeral but that's fine — the merged model is only needed
> for this session's DPO run. Only the small adapters go to `/kaggle/working`.

## Cell 5 — DPO on top of the merged SFT model (fresh adapter)
```python
!accelerate launch --config_file accelerate_configs/kaggle.yaml \
    train_dpo.py --config config_dpo_gpu.yaml
```

## Cell 6 — three-way eval (base vs SFT vs SFT+DPO)
The eval is **programmatic** (compares parsed JSON actions to exact gold labels) —
no judge model, no API key needed.
```python
%cd /kaggle/working/aligned-assistant/eval
!python run_eval.py \
    --eval_prompts ../data/eval/prompts.jsonl \
    --base_model Qwen/Qwen2.5-7B-Instruct \
    --sft_adapter /kaggle/working/checkpoints/sft-qlora \
    --dpo_adapter /kaggle/working/checkpoints/dpo-qlora \
    --out /kaggle/working/eval_report.json
```
It prints the base/SFT/SFT+DPO comparison table and writes `eval_report.json`
(the numbers for the README results table).

## Cell 7 — persist what you want to keep
Everything under `/kaggle/working` is saved as the notebook's **Output** when the
session ends (Save Version → Save & Run All). Download from there, or push the
adapters to the HF Hub by setting `push_to_hub: true` in the configs.

Keep for your portfolio:
- `checkpoints/sft-qlora/` and `checkpoints/dpo-qlora/` (the adapters — tens of MB)
- `eval_report.json` (the numbers that go in the README results table)

---

## Rough timing on a single T4
| Stage | ~Time (300–800 SFT ex, 200–500 DPO pairs) |
|-------|-------------------------------------------|
| Model download (first run) | 5–10 min |
| SFT (3 epochs)             | 30–60 min |
| Merge                      | 3–5 min   |
| DPO (2 epochs)             | 30–60 min |
| Eval (30–50 prompts × 3 models) | 20–40 min |

Comfortably one session. If you hit the 12h wall mid-way, the SFT adapter in
`/kaggle/working` survives — resume from Cell 4 in a fresh session (re-run the
merge, since `/kaggle/temp` is wiped).
