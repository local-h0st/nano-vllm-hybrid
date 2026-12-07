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

prompt ="""
        请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
        具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
        什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
        """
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
        break

    if next_token_id == 248046:
        break
    else:
        prompt += next_token
        print(prompt)
