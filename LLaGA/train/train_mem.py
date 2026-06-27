# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
# Make it more memory efficient by monkey patching the LLaMA model with FlashAttn.

# Need to call this before importing transformers.
import os
import sys
sys.path.append(".")
sys.path.append("./utils")

disable_flash_attn = os.environ.get("LLAGA_DISABLE_FLASH_ATTN", "0") == "1"
if not disable_flash_attn:
    try:
        from llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        replace_llama_attn_with_flash_attn()
    except Exception as e:
        print(f"[train_mem] FlashAttention patch skipped due to error: {e}")
else:
    print("[train_mem] FlashAttention patch disabled by LLAGA_DISABLE_FLASH_ATTN=1")

from train import _train

if __name__ == "__main__":
    _train()
