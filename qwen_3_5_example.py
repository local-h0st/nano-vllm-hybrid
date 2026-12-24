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


# TODO 如果 kv cache 抢占了，delta net 的状态会受影响吗？好像不会？思考一下，GPT 说下轮调度看到空的 block_table，就要求 delta_net_cache_slot_id == -1
# TODO 前缀缓存命中之后 GDN 状态会错误
# TODO cuda graph 没适配
# TODO 在线解码
# TODO 读写 delta net cache 也换成 Triton 版本，更快，直接算子融合
# TODO 压力测试等
# TODO 混合精度量化
# GDN 中间状态的缓存，能不能有一个前提假设，就是前缀命中的概率与 prompt 的长度成正比？或者另一个假设，不同位置的命中概率不一样
# 越后面的 token 位置命中概率越低，越前面的 token 命中概率越高，因此中间状态应该是越靠前越密集
# TODO 把内存用起来，模型太大时牺牲时间也要确保能正常运行

def check_cache_manager(llm):
    cm = llm.scheduler.cache_manager
    sm = cm.slot_manager

    # 1. 检查 KV Block
    assert not cm.used_block_ids
    assert all(block.ref_count == 0 for block in cm.blocks)

    assert len(cm.free_block_ids) == len(cm.blocks)
    assert len(set(cm.free_block_ids)) == len(cm.free_block_ids)

    # 2. 检查 GDN Slot
    if sm is not None:
        assert not sm.used_slot_ids
        assert all(ref == 0 for ref in sm.slot_ref_count)

        assert len(sm.free_slot_ids) == len(sm.slot_ref_count)
        assert len(set(sm.free_slot_ids)) == len(sm.free_slot_ids)

    # 3. 检查调度队列
    assert not llm.scheduler.running
    assert not llm.scheduler.waiting

    print("Cache manager check passed!")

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


def main():
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path="Qwen/Qwen3.5-0.8B",
        local_files_only=True,
    )
    model_path = snapshot_download(
        repo_id="Qwen/Qwen3.5-0.8B",
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )

    llm = LLM(
        model_path,
        enforce_eager = True,
        max_num_batched_tokens = 128,
        max_num_seqs = 16,
        num_delta_net_cache_slots = 64  # TODO 现在是手动指定，后面交给 warmup 去自己决定改如何划分 state pool 和 kv cache 显存分配
        # max_model_len = 32,
    )

    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=100,
        ignore_eos=False,
    )

    # prompts = [
    #     "用一句话介绍你自己",
    #     "Introduce the difference between deepseek and qwen, in less then 100 words.",
    #     """
    #     07，有严重情感障碍、重度双相情感障碍（伴精神病性特征/快速循环/混合发作）、重度抑郁发作、重度焦虑障碍、广泛性焦虑障碍、惊恐障碍、社交焦虑障碍、强迫症、创伤后应激障碍、复杂性创伤后应激障碍、适应障碍、边缘型人格障碍、偏执型/分裂型/回避型/依赖型人格障碍、精神分裂症谱系障碍、分裂情感性障碍、短暂精神病性障碍、妄想障碍、解离性身份障碍、人格解体/现实解体障碍、躯体症状障碍、疑病障碍、转换障碍、神经性厌食/贪食/暴食障碍、物质使用障碍、酒精/镇静催眠药使用障碍、ADHD、抽动障碍、睡眠-觉醒节律障碍、慢性失眠、情绪调节障碍、冲动控制障碍、非自杀性自伤史、自杀意念史。社会中毒方面：社会中毒晚期、职场PTSD、原生家庭创伤后遗症、亲密关系PTSD、精神内耗、情绪耗竭、burnout、恐惧型人格、回避型依恋、焦虑型依恋、有点幽默，喜欢看一些历史心理玄学什么的吧，想找一个互相成长的[惊喜]
    #     """,
    #     "东市买骏马，西市买特勒，高市买早苗，特价买朗普，降价买介石，袁价买世凯，忘了买精卫",
    #     """
    #     请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
    #     具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
    #     什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
    #     """,
    #     "列出 30 以内全部 prime.",
    #     "角松敏生的香港街灯这首歌是属于 citypop 吗？",
    #     "为什么大家都愿意用Gemini 4 Neon？",
    #     """
    #     休息了几天整理资产和计划，看评论区和后台私信收了一堆带问题的留言，所以我把这两年的一些随想汇总了一下，本篇内容较长，但没有财富密码，
    #     也没鸡汤，比较无聊。我这个号发真话少之又少，类似的内容仅此一篇，不会再发。如果你是关心我的粉丝或者想了解我的人，可以继续阅读，
    #     否则请略过。当国内自媒体渲染我因为前几天暴跌做空获利几百万翻身，而我的实际情况是现货回撤，套利盈利的时候，我再一次明白，
    #     真相并不是人们所关注的，你在网上看到的多半是别人想让你看到的，在金字塔结构的行业里，不，在任何行业里，在金字塔底的你，我的朋友，
    #     看到的永远是最简明易懂，最符合大众印象的谎言。木秀于林，风必摧之。
    #     """,
    #     "Isn't this O-bon tray just too pretty? The glass sparkles in the light, so I could look at it forever (pr)",
    #     """
    #     夜の森をそのまま閉じ込めたような絵本仕立てのワンピース。キツネやウサギ、フクロウたちが夜の森をそっと歩き回る。
    #     そんな一瞬を切り取ったようなデザインが全身を彩ります。毛並みや瞳の輝きまで丁寧に描かれた動物たちは今にも動き出しそう。
    #     袖を通すたびに小さな森の物語が始まります。
    #     """,
    #     "美联储利率上限都 4.25% 了。如果按最新点阵图，明年再加两次的话，上限可能 4.75%。那马斯克的预言可能真要应验了，明年大概率一些行业要钱荒。。",
    #     "#################### 占位用，你回复一句话就行了",
    #     "用一句话介绍你自己",
    #     "Introduce the difference between deepseek and qwen, in less then 100 words.",
    #     """
    #     07，有严重情感障碍、重度双相情感障碍（伴精神病性特征/快速循环/混合发作）、重度抑郁发作、重度焦虑障碍、广泛性焦虑障碍、惊恐障碍、社交焦虑障碍、强迫症、创伤后应激障碍、复杂性创伤后应激障碍、适应障碍、边缘型人格障碍、偏执型/分裂型/回避型/依赖型人格障碍、精神分裂症谱系障碍、分裂情感性障碍、短暂精神病性障碍、妄想障碍、解离性身份障碍、人格解体/现实解体障碍、躯体症状障碍、疑病障碍、转换障碍、神经性厌食/贪食/暴食障碍、物质使用障碍、酒精/镇静催眠药使用障碍、ADHD、抽动障碍、睡眠-觉醒节律障碍、慢性失眠、情绪调节障碍、冲动控制障碍、非自杀性自伤史、自杀意念史。社会中毒方面：社会中毒晚期、职场PTSD、原生家庭创伤后遗症、亲密关系PTSD、精神内耗、情绪耗竭、burnout、恐惧型人格、回避型依恋、焦虑型依恋、有点幽默，喜欢看一些历史心理玄学什么的吧，想找一个互相成长的[惊喜]
    #     """,
    #     "东市买骏马，西市买特勒，高市买早苗，特价买朗普，降价买介石，袁价买世凯，忘了买精卫",
    #     """
    #     请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
    #     具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
    #     什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
    #     """,
    #     "列出 30 以内全部 prime.",
    #     "角松敏生的香港街灯这首歌是属于 citypop 吗？",
    #     "为什么大家都愿意用Gemini 4 Neon？",
    #     """
    #     休息了几天整理资产和计划，看评论区和后台私信收了一堆带问题的留言，所以我把这两年的一些随想汇总了一下，本篇内容较长，但没有财富密码，
    #     也没鸡汤，比较无聊。我这个号发真话少之又少，类似的内容仅此一篇，不会再发。如果你是关心我的粉丝或者想了解我的人，可以继续阅读，
    #     否则请略过。当国内自媒体渲染我因为前几天暴跌做空获利几百万翻身，而我的实际情况是现货回撤，套利盈利的时候，我再一次明白，
    #     真相并不是人们所关注的，你在网上看到的多半是别人想让你看到的，在金字塔结构的行业里，不，在任何行业里，在金字塔底的你，我的朋友，
    #     看到的永远是最简明易懂，最符合大众印象的谎言。木秀于林，风必摧之。
    #     """,
    #     "Isn't this O-bon tray just too pretty? The glass sparkles in the light, so I could look at it forever (pr)",
    #     """
    #     夜の森をそのまま閉じ込めたような絵本仕立てのワンピース。キツネやウサギ、フクロウたちが夜の森をそっと歩き回る。
    #     そんな一瞬を切り取ったようなデザインが全身を彩ります。毛並みや瞳の輝きまで丁寧に描かれた動物たちは今にも動き出しそう。
    #     袖を通すたびに小さな森の物語が始まります。
    #     """,
    #     "美联储利率上限都 4.25% 了。如果按最新点阵图，明年再加两次的话，上限可能 4.75%。那马斯克的预言可能真要应验了，明年大概率一些行业要钱荒。。",
    # ][:]


    prompts = [
        "1" * 800,
        "2" * 200,
        "1" * 850,
    ]


    # prompts = [
    #     tokenizer.apply_chat_template(
    #         [{"role": "user", "content": prompt}],
    #         tokenize=False,
    #         add_generation_prompt=True,
    #     )
    #     for prompt in prompts
    # ]

    outputs = llm.generate(
        prompts=prompts,
        sampling_params=sampling_params,
    )

    for i in range(len(prompts)):
        print(f"###### prompt and text ######\n{prompts[i]}\n------------\n{outputs[i]['text']}\n###### end ######\n\n")



if __name__ == "__main__":
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path="Qwen/Qwen3.5-0.8B",
        local_files_only=True,
    )
    model_path = snapshot_download(
        repo_id="Qwen/Qwen3.5-0.8B",
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )

    llm = LLM(
        model_path,
        enforce_eager = True,
        max_num_batched_tokens = 128,
        max_num_seqs = 2,
        num_delta_net_cache_slots = 6,
        num_kvcache_blocks = 5,
    )

    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=40,
        ignore_eos=True,
    )

    outputs = llm.generate([
        "1" * 500,
        "2" * 500,
    ], sampling_params)

    assert all(len(o["token_ids"]) == 40 for o in outputs)
    check_cache_manager(llm)