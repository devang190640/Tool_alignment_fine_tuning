"""
Loads the base model + DPO adapter once at process startup, exposes a single
generate() call. Kept separate from main.py so it can be unit tested and so
the same loading pattern can be reused by eval/run_eval.py.
"""

import logging
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import tool_format as tf  # the shared prompt/output contract (same file used to build the data)

logger = logging.getLogger(__name__)

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "../checkpoints/dpo-qlora")
# Default off: 4-bit needs bitsandbytes (CUDA-only). Set true on a GPU box.
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "false").lower() == "true"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class InferenceEngine:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.adapter_loaded = False

    def load(self):
        logger.info(f"Loading base model: {BASE_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        quant_config = None
        device = pick_device()
        if LOAD_IN_4BIT:
            # 4-bit path (CUDA only). device_map="auto" lets accelerate place shards.
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                quantization_config=quant_config,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            # Full-precision path (MPS/CPU/CUDA). Load then move to the picked device;
            # device_map="auto" is a no-op without accelerate's GPU offload.
            logger.info(f"Loading on device: {device}")
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
            ).to(device)

        if os.path.isdir(ADAPTER_PATH):
            logger.info(f"Loading adapter: {ADAPTER_PATH}")
            self.model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
            self.adapter_loaded = True
        else:
            logger.warning(f"No adapter found at {ADAPTER_PATH}, serving base model unmodified.")
            self.model = base_model
            self.adapter_loaded = False

        self.model.eval()
        logger.info("Model ready.")

    def generate(self, query: str, tools: list[dict], max_new_tokens: int = 256) -> tuple[dict | None, str, int, int]:
        """Given a user query + available tools, return the parsed action.

        Greedy decode (do_sample=False): function calling wants a deterministic,
        well-formed decision, not sampled variety. Uses the same build_messages /
        parse_action contract the training data was built with.
        """
        messages = tf.build_messages(tools, query)
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0][input_ids.shape[-1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        action = tf.parse_action(raw)  # None if the model produced invalid JSON
        return action, raw, input_ids.shape[-1], len(new_tokens)


engine = InferenceEngine()
