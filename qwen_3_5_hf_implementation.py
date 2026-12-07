import torch
from sympy import content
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

prompt = "用一句话介绍你自己"
prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )



while True:
    input_ids = tokenizer(
        prompt,
        return_tensors="pt",
    ).input_ids.cuda()
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, -1, :]

    values, indices = logits.topk(10, dim=-1)
    found = False
    next_token = None
    next_token_id = None

    for value, idx in zip(values[0], indices[0]):
        token = tokenizer.decode([idx.item()])
        print(idx.item(), repr(token), value.item())
        if not found:
            next_token = token
            next_token_id = idx.item()
            found = True

    if next_token_id == 248046:
        break
    else:
        prompt += next_token
        print(prompt)
