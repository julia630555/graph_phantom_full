
import sys
import os
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from model.builder import load_pretrained_model

model_path = "/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--Runjin--llaga-vicuna-7b-simteg-ND-classification_expert-linear-projector/snapshots/0324057fb011d3877c3e0d8ec72784edefc496db"
model_base = "/home/shizitong/data/LLAGA_BACKDOOR/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
model_name = "llaga-vicuna" # Force llaga

try:
    print(f"Testing load_pretrained_model with name: {model_name}")
    tokenizer, model, context_len = load_pretrained_model(
        model_path,
        model_base,
        model_name,
        device_map=None
    )
    model = model.to("cuda:0")
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
