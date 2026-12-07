import os

import torch
from click import prompt
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, SentencePieceBackend, TokenizersBackend

from nanovllm import SamplingParams
from nanovllm.models.qwen3_5 import Qwen35ForCausalLM
from nanovllm.utils.loader import load_model_qwen3_5
from nanovllm.llm import LLM
from nanovllm.utils.context import set_context, get_context, reset_context
from transformers import AutoTokenizer


# TODO 如果 kv cache 抢占了，delta net 的状态会受影响吗？好像不会？思考一下


def load_weight():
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
        load_model_qwen3_5(model, model_path)
        model.eval()
        print("Weight loading completed!")
        return model


@torch.inference_mode() # close auto grad
def prefill_forward_test():
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path="Qwen/Qwen3.5-2B",
        local_files_only=True,
    )
    model = load_weight()
    # noinspection PyCallingNonCallable
    input_ids = tokenizer(
        "我手搓的 qwen3.5实现和 Transformer 官方的实现 prefill logits 分布一致了，好爽！",
        return_tensors="pt",
    ).input_ids.to("cuda:0")
    print(input_ids.shape)
    seq_len = input_ids.shape[1]
    cu_seq_lens = torch.tensor(
        [0, seq_len],
        dtype=torch.int32,
        device=input_ids.device,
    )

    set_context(
        is_prefill=True,
        cu_seqlens_q=cu_seq_lens,
        cu_seqlens_k=cu_seq_lens,
        max_seqlen_q=seq_len,
        max_seqlen_k=seq_len,
    )
    position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

    hidden_states = model(input_ids=input_ids, position_ids=position_ids)
    logits = model.compute_logits(hidden_states)
    print(logits.shape)

    values, indices = logits.topk(10, dim=-1)
    for value, idx in zip(values[0], indices[0]):
        token = tokenizer.decode([idx.item()])
        print(idx.item(), repr(token), value.item())


if __name__ == "__main__":
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path="Qwen/Qwen3.5-2B",
        local_files_only=True,
    )
    model_path = snapshot_download(
        repo_id="Qwen/Qwen3.5-2B",
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )

    llm = LLM(
        model_path,
        enforce_eager = True,
        max_num_batched_tokens = 64,
        max_num_seqs = 2,
        max_model_len = 32,
    )

    sampling_params = SamplingParams(
        temperature=0.01,
        max_tokens=2,
        ignore_eos=False,
    )

    prompts = [
        "用一句话介绍你自己",
        # "Introduce the difference between deepseek and qwen, in less then 100 words.",
        """
        请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
        具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
        什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
        """,
        # "列出 30 以内全部 prime.",
        # "角松敏生的香港街灯这首歌是属于 citypop 吗？",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    outputs = llm.generate(
        prompts=prompts,
        sampling_params=sampling_params,
    )

    print(outputs)