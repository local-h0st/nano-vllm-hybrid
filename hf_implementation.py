import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3.5-2B"

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    local_files_only=True,
).to("cuda:0")

model.eval()

prompt = "我手搓的 qwen3.5实现和 Transformer 官方的实现 prefill logits 分布一致了，好爽！"

input_ids = tokenizer(
    prompt,
    return_tensors="pt",
).input_ids.cuda()

with torch.inference_mode():
    logits = model(input_ids=input_ids).logits[:, -1, :]

values, indices = logits.topk(10, dim=-1)

for value, idx in zip(values[0], indices[0]):
    token = tokenizer.decode([idx.item()])
    print(idx.item(), repr(token), value.item())