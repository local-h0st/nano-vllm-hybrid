import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from nanovllm.models.qwen3_5 import Qwen35ForCausalLM
from nanovllm.utils.loader import load_model_qwen35

if __name__ == "__main__":
    model_path = snapshot_download(
        repo_id="Qwen/Qwen3.5-2B",
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )
    config = AutoConfig.from_pretrained("Qwen/Qwen3.5-2B")
    text_config = config.text_config

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda:0"):
        model = Qwen35ForCausalLM(text_config)
        print(
            "Allocated:",
            torch.cuda.memory_allocated() / 1024 ** 3,
            "GiB"
        )
        load_model_qwen35(model, model_path)
        model.eval()

        print("Weight loading completed!")