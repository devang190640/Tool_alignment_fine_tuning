"""
Merge a LoRA/QLoRA SFT adapter into an fp16 copy of the base model.

Why this exists: train_dpo.py loads its starting model with
AutoModelForCausalLM.from_pretrained(model_name_or_path) (see alignment/
model_utils.py:get_model), which expects a FULL model directory and cannot load
a bare adapter dir. So the SFT->DPO chain needs a real merged model to point at.

Why merge in fp16 (not on the 4-bit base): merging a LoRA adapter back into a
4-bit-quantized base is lossy. We instead reload the base in fp16, apply the
adapter, merge losslessly, and save. DPO then re-quantizes this merged model to
4-bit on load — so we still train QLoRA, we just didn't corrupt the weights to
get there.

Runs on CPU by default to avoid competing with training for the 16 GB of T4
VRAM; a 7B fp16 merge fits comfortably in Kaggle's ~30 GB of CPU RAM.

Usage:
    python merge_adapter.py \
        --base_model Qwen/Qwen2.5-7B-Instruct \
        --adapter /kaggle/working/checkpoints/sft-qlora \
        --out /kaggle/temp/sft-merged
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True, help="HF id or path of the base model")
    parser.add_argument("--adapter", required=True, help="Path to the SFT adapter dir")
    parser.add_argument("--out", required=True, help="Where to write the merged fp16 model")
    parser.add_argument("--device", default="cpu", help="cpu (safe) or cuda")
    args = parser.parse_args()

    print(f"Loading base model {args.base_model} in fp16 on {args.device} ...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map=args.device,
    )

    print(f"Applying adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(base, args.adapter)

    print("Merging adapter into base weights (lossless in fp16) ...")
    model = model.merge_and_unload()

    print(f"Saving merged model + tokenizer to {args.out} ...")
    model.save_pretrained(args.out, safe_serialization=True)
    # Carry the tokenizer along so the merged dir is a self-contained model.
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(args.out)

    print("Done. Point config_dpo_gpu.yaml:model_name_or_path at this directory.")


if __name__ == "__main__":
    main()
