from collections import defaultdict

import torch
from sympy import content
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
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


def verify_logits():
    model_id = "Qwen/Qwen3.5-0.8B"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda:0")
    model.eval()

    pt_names = ["baseline", "mixed", "prefix_cache", "preemption"]
    with torch.inference_mode():
        for pt_name in pt_names:
            records = torch.load(f"./logits/{pt_name}.pt", map_location="cpu")
            groups = defaultdict(list)
            for record in records:
                groups[record["seq_id"]].append(record)
            results = []

            for seq_id, seq_records in groups.items():
                # 按 token 长度排序
                seq_records.sort(key=lambda r: len(r["token_ids"]))
                assert len(seq_records) == 40
                lengths = [len(r["token_ids"]) for r in seq_records]
                assert lengths == list(range(lengths[0], lengths[0] + 40))
                # 取最长的历史序列
                token_ids = seq_records[-1]["token_ids"]
                input_ids = torch.tensor(
                    token_ids,
                    dtype=torch.long,
                    device="cuda:0",
                ).unsqueeze(0)
                # Hugging Face 完整 Forward
                hf_logits = model(
                    input_ids=input_ids,
                    use_cache=False,
                ).logits[0]
                assert hf_logits.shape[0] == len(token_ids)

                for record in seq_records:
                    length = len(record["token_ids"])
                    # 确认不同轮次的历史确实是最长序列的前缀
                    assert record["token_ids"] == token_ids[:length]
                    nano = record["logits"].float().cpu()
                    hf = hf_logits[length - 1].float().cpu()
                    assert nano.shape == hf.shape
                    assert torch.isfinite(nano).all()
                    assert torch.isfinite(hf).all()
                    diff = (nano - hf).abs()
                    nano_top10 = nano.topk(10).indices
                    hf_top10 = hf.topk(10).indices
                    result = {
                        "seq_id": seq_id,
                        "length": length,
                        "max_error": diff.max().item(),
                        "mean_error": diff.mean().item(),
                        "cosine_similarity":
                            torch.nn.functional.cosine_similarity(
                                nano, hf, dim=0
                            ).item(),
                        "top1_match":
                            nano.argmax().item() == hf.argmax().item(),
                        "top10_overlap":
                            torch.isin(nano_top10, hf_top10).sum().item(),
                    }
                    results.append(result)
                    print(
                        f"seq={seq_id:3d}, "
                        f"len={length:4d}, "
                        f"max={result['max_error']:.6f}, "
                        f"mean={result['mean_error']:.6f}, "
                        f"cos={result['cosine_similarity']:.8f}, "
                        f"top1={result['top1_match']}, "
                        f"top10={result['top10_overlap']}/10"
                    )
                del hf_logits, input_ids

            print(f"\n===== {pt_name} =====")
            print(f"Total records: {len(results)}")
            print(
                "Max error:",
                max(r["max_error"] for r in results)
            )
            print(
                "Average mean error:",
                sum(r["mean_error"] for r in results) / len(results)
            )
            print(
                "Average cosine similarity:",
                sum(r["cosine_similarity"] for r in results) / len(results)
            )
            print(
                "Top1 accuracy:",
                sum(r["top1_match"] for r in results) / len(results)
            )
            print(
                "Average Top10 overlap:",
                sum(r["top10_overlap"] for r in results) / len(results)
            )
            print(
                "Worst record:",
                max(results, key=lambda r: r["mean_error"])
            )



if __name__ == "__main__":
    verify_logits()