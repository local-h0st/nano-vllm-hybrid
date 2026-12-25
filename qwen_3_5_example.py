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
# TODO Astra 看完我的代码之后又找出了两个很隐蔽的 bug，记得看一下

def check_cache_manager(llm):
    cm = llm.scheduler.cache_manager

    # 1. 检查 KV Block
    assert not cm.used_block_ids
    assert all(block.ref_count == 0 for block in cm.blocks)

    assert len(cm.free_block_ids) == len(cm.blocks)
    assert len(set(cm.free_block_ids)) == len(cm.free_block_ids)

    # 2. 检查 GDN Slot
    assert not cm.used_slot_ids
    assert all(ref == 0 for ref in cm.slot_ref_count)

    assert len(cm.free_slot_ids) == len(cm.slot_ref_count)
    assert len(set(cm.free_slot_ids)) == len(cm.free_slot_ids)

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


def main(model="Qwen/Qwen3.5-2B"):
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model,
        local_files_only=True,
    )
    model_path = snapshot_download(
        repo_id=model,
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )

    prompts = [
        "用一句话介绍你自己",
        "Introduce the difference between deepseek and qwen, in less then 100 words.",
        """
        07，有严重情感障碍、重度双相情感障碍（伴精神病性特征/快速循环/混合发作）、重度抑郁发作、重度焦虑障碍、广泛性焦虑障碍、惊恐障碍、社交焦虑障碍、强迫症、创伤后应激障碍、复杂性创伤后应激障碍、适应障碍、边缘型人格障碍、偏执型/分裂型/回避型/依赖型人格障碍、精神分裂症谱系障碍、分裂情感性障碍、短暂精神病性障碍、妄想障碍、解离性身份障碍、人格解体/现实解体障碍、躯体症状障碍、疑病障碍、转换障碍、神经性厌食/贪食/暴食障碍、物质使用障碍、酒精/镇静催眠药使用障碍、ADHD、抽动障碍、睡眠-觉醒节律障碍、慢性失眠、情绪调节障碍、冲动控制障碍、非自杀性自伤史、自杀意念史。社会中毒方面：社会中毒晚期、职场PTSD、原生家庭创伤后遗症、亲密关系PTSD、精神内耗、情绪耗竭、burnout、恐惧型人格、回避型依恋、焦虑型依恋、有点幽默，喜欢看一些历史心理玄学什么的吧，想找一个互相成长的[惊喜]
        """,
        "东市买骏马，西市买特勒，高市买早苗，特价买朗普，降价买介石，袁价买世凯，忘了买精卫",
        """
        请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
        具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
        什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
        """,
        "列出 30 以内全部 prime.",
        "角松敏生的香港街灯这首歌是属于 citypop 吗？",
        "为什么大家都愿意用Gemini 4 Neon？",
        """
        休息了几天整理资产和计划，看评论区和后台私信收了一堆带问题的留言，所以我把这两年的一些随想汇总了一下，本篇内容较长，但没有财富密码，
        也没鸡汤，比较无聊。我这个号发真话少之又少，类似的内容仅此一篇，不会再发。如果你是关心我的粉丝或者想了解我的人，可以继续阅读，
        否则请略过。当国内自媒体渲染我因为前几天暴跌做空获利几百万翻身，而我的实际情况是现货回撤，套利盈利的时候，我再一次明白，
        真相并不是人们所关注的，你在网上看到的多半是别人想让你看到的，在金字塔结构的行业里，不，在任何行业里，在金字塔底的你，我的朋友，
        看到的永远是最简明易懂，最符合大众印象的谎言。木秀于林，风必摧之。
        """,
        "Isn't this O-bon tray just too pretty? The glass sparkles in the light, so I could look at it forever (pr)",
        """
        夜の森をそのまま閉じ込めたような絵本仕立てのワンピース。キツネやウサギ、フクロウたちが夜の森をそっと歩き回る。
        そんな一瞬を切り取ったようなデザインが全身を彩ります。毛並みや瞳の輝きまで丁寧に描かれた動物たちは今にも動き出しそう。
        袖を通すたびに小さな森の物語が始まります。
        """,
        "美联储利率上限都 4.25% 了。如果按最新点阵图，明年再加两次的话，上限可能 4.75%。那马斯克的预言可能真要应验了，明年大概率一些行业要钱荒。。",
        "#################### 占位用，你回复一句话就行了",
        "用一句话介绍你自己",
        "Introduce the difference between deepseek and qwen, in less then 100 words.",
        """
        07，有严重情感障碍、重度双相情感障碍（伴精神病性特征/快速循环/混合发作）、重度抑郁发作、重度焦虑障碍、广泛性焦虑障碍、惊恐障碍、社交焦虑障碍、强迫症、创伤后应激障碍、复杂性创伤后应激障碍、适应障碍、边缘型人格障碍、偏执型/分裂型/回避型/依赖型人格障碍、精神分裂症谱系障碍、分裂情感性障碍、短暂精神病性障碍、妄想障碍、解离性身份障碍、人格解体/现实解体障碍、躯体症状障碍、疑病障碍、转换障碍、神经性厌食/贪食/暴食障碍、物质使用障碍、酒精/镇静催眠药使用障碍、ADHD、抽动障碍、睡眠-觉醒节律障碍、慢性失眠、情绪调节障碍、冲动控制障碍、非自杀性自伤史、自杀意念史。社会中毒方面：社会中毒晚期、职场PTSD、原生家庭创伤后遗症、亲密关系PTSD、精神内耗、情绪耗竭、burnout、恐惧型人格、回避型依恋、焦虑型依恋、有点幽默，喜欢看一些历史心理玄学什么的吧，想找一个互相成长的[惊喜]
        """,
        "东市买骏马，西市买特勒，高市买早苗，特价买朗普，降价买介石，袁价买世凯，忘了买精卫",
        """
        请帮我分析一下在本地部署大语言模型时，使用 4-bit 量化（如 AWQ 或 GPTQ）和 FP16/BF16 原生精度的主要权衡。
        具体请从显存占用与推理吞吐量的变化、数学推理、代码生成和长文本指令遵循上的潜在精度损失，以及在消费级显卡上，
        什么情况下应该优先选量化，什么情况下建议保留 BF16。请清晰作答，不要分点，结尾给出一条简短的选型建议。
        """,
        "列出 30 以内全部 prime.",
        "角松敏生的香港街灯这首歌是属于 citypop 吗？",
        "为什么大家都愿意用Gemini 4 Neon？",
        """
        休息了几天整理资产和计划，看评论区和后台私信收了一堆带问题的留言，所以我把这两年的一些随想汇总了一下，本篇内容较长，但没有财富密码，
        也没鸡汤，比较无聊。我这个号发真话少之又少，类似的内容仅此一篇，不会再发。如果你是关心我的粉丝或者想了解我的人，可以继续阅读，
        否则请略过。当国内自媒体渲染我因为前几天暴跌做空获利几百万翻身，而我的实际情况是现货回撤，套利盈利的时候，我再一次明白，
        真相并不是人们所关注的，你在网上看到的多半是别人想让你看到的，在金字塔结构的行业里，不，在任何行业里，在金字塔底的你，我的朋友，
        看到的永远是最简明易懂，最符合大众印象的谎言。木秀于林，风必摧之。
        """,
        "Isn't this O-bon tray just too pretty? The glass sparkles in the light, so I could look at it forever (pr)",
        """
        夜の森をそのまま閉じ込めたような絵本仕立てのワンピース。キツネやウサギ、フクロウたちが夜の森をそっと歩き回る。
        そんな一瞬を切り取ったようなデザインが全身を彩ります。毛並みや瞳の輝きまで丁寧に描かれた動物たちは今にも動き出しそう。
        袖を通すたびに小さな森の物語が始まります。
        """,
        "美联储利率上限都 4.25% 了。如果按最新点阵图，明年再加两次的话，上限可能 4.75%。那马斯克的预言可能真要应验了，明年大概率一些行业要钱荒。。",
    ][:]

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    llm = LLM(
        model_path,
        enforce_eager = True,
        max_num_batched_tokens = 128,
        max_num_seqs = 8,
        num_delta_net_cache_slots = 16  # TODO 现在是手动指定，后面交给 warmup 去自己决定改如何划分 state pool 和 kv cache 显存分配
        # max_model_len = 32,
    )

    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=3,
        ignore_eos=False,
    )


    outputs = llm.generate(
        prompts=prompts,
        sampling_params=sampling_params,
    )
    check_cache_manager(llm)
    for i in range(len(prompts)):
        print(f"###### prompt and text ######\n{prompts[i]}\n------------\n{outputs[i]['text']}\n###### end ######\n\n")

def save_raw_logits(test_round: int):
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

    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=40,
        ignore_eos=True,
    )

    text_a = """
    在现代大语言模型推理系统中，计算资源和显存资源的分配直接影响服务吞吐量与响应延迟。传统的静态批处理需要等待同一批次中的所有请求完成，才能开始处理下一批请求。然而，不同用户的输入长度和输出长度往往具有很大的差异，这会导致部分计算资源在请求结束之后处于空闲状态。
    Continuous Batching 的核心思想是在每一次模型迭代之前重新组织参与计算的请求。已经完成的请求可以立即退出批次，新到达的请求则可以利用释放出来的计算资源加入批次。这种调度方式能够提高 GPU 利用率，但也给缓存管理带来了新的挑战。
    在自回归文本生成过程中，Transformer 的注意力机制需要访问之前所有 token 对应的 Key 和 Value。如果每次生成新 token 时都重新计算整个历史序列，计算成本将随着上下文长度不断增加。因此，推理引擎通常使用 KV Cache 保存历史计算结果。
    Paged Attention 借鉴了操作系统中的分页机制，将连续的逻辑序列映射到不连续的物理显存块。每个请求拥有独立的 block table，通过逻辑块编号查找实际的物理块。这样的设计不仅能够减少显存碎片，也为不同请求共享相同的前缀提供了基础。
    对于具有混合注意力结构的语言模型，缓存管理问题更加复杂。除了传统的 KV Cache，还需要保存线性注意力层的递推状态以及因果卷积使用的历史输入。这些状态不能像普通注意力缓存一样直接按照 token 维度任意切分。
    一种可行的解决方案是在特定的逻辑块边界保存递推状态的快照。当新的请求具有相同的历史前缀时，推理系统能够找到最近的有效快照，从该位置继续计算后续 token，而不必从序列起点重新执行所有模型层。
    然而，状态快照本身也会占用显存。如果保存频率过高，能够同时服务的请求数量可能减少。如果保存频率过低，则会增加缓存命中之后的重计算开销。如何根据请求长度、历史访问频率和显存压力动态选择保存位置，是一个值得研究的问题。
    在资源不足的情况下，调度器还可能抢占正在生成的请求。被抢占的请求需要释放当前持有的显存资源，但已经完成的计算结果仍然可以保留，直到对应的物理资源被其他请求重新分配。
    请结合上述背景，分析混合架构语言模型推理系统中的主要设计难点。重点讨论缓存资源的生命周期管理、引用计数、前缀命中策略、调度公平性以及计算与显存之间的权衡，并提出合理的性能优化方向。最后说明这些优化措施可能引入哪些新的正确性问题，以及应该如何设计测试来验证系统。
    """

    text_b = """
    城市公共交通系统是一座现代城市的重要基础设施。随着城市人口不断增加，居民的通勤距离逐渐延长，传统的地面道路交通面临越来越大的压力。轨道交通具有运输能力强、运行时间相对稳定以及单位乘客能源消耗较低等特点，因此成为许多大型城市交通规划的重点。
    然而，建设地铁线路并不是简单地连接人口密集的区域。规划人员需要综合考虑居民的出行需求、就业岗位分布、商业中心位置、地形条件以及建设和运营成本。一条线路在开通初期可能具有较低的客流量，但随着沿线地区的发展，其长期价值可能逐渐显现。
    不同交通方式之间的换乘效率也会影响居民的实际出行体验。如果乘客需要经过较长的步行距离才能从公交车站进入地铁车站，那么即使轨道交通本身拥有较高的运行速度，整体通勤时间仍然可能缺乏竞争力。
    此外，城市交通具有明显的时间和空间不均衡性。工作日上午，大量居民从住宅区前往商务办公区；傍晚则出现相反方向的客流。在周末和节假日，商业综合体、景区以及公共文化设施周边可能产生新的出行高峰。
    交通管理部门可以利用历史客流数据、实时车辆位置和天气信息预测未来一段时间的运输需求，并根据预测结果调整列车发车间隔和公交运力。合理的动态调度不仅能够降低乘客等待时间，也有助于避免在客流较低的时段浪费能源。
    但是，过度依赖预测模型也可能产生风险。例如，大型活动结束、突发恶劣天气或者道路临时关闭，都可能使实际交通需求偏离历史规律。因此，交通系统还需要具备一定的冗余能力，并能够在异常情况下迅速调整运营方案。
    从长期来看，公共交通的发展还会影响城市空间结构。交通便利的区域更容易吸引商业投资和居民入住，而交通条件较差的区域可能面临发展困难。因此，交通规划不应仅仅关注现有客流，也应该考虑未来城市发展方向和不同社会群体的出行公平性。
    请从城市规划、交通工程、经济成本和居民生活质量四个角度分析上述问题，说明如何建立高效且具有韧性的城市公共交通系统，并讨论人工智能技术在交通需求预测和动态运力调度中的应用价值。其实这里好像字数并没有到 500 个 token 以上，
    所以我现在胡言乱语先补充几个字企图把 token 数量拉到 500 以上这样就能方便测试了，不知道现在行不行。千问大小姐一定要给力呀！不过你回答还是按照前面的 prompt 来回答，虽然这个 prompt 只是测试用但你依旧要认真对待。
    """

    tokens_a = tokenizer.encode(text_a, add_special_tokens=False)
    tokens_b = tokenizer.encode(text_b, add_special_tokens=False)
    tokens_shared = tokenizer.encode(
        text_a + "\n\n" + text_b,
        add_special_tokens=False,
    )
    print(len(tokens_a), len(tokens_b), len(tokens_shared))
    assert len(tokens_a) >= 500
    assert len(tokens_b) >= 500
    assert len(tokens_shared) >= 900


    ##### round 1 #####
    if test_round == 1:
        llm = LLM(
            model_path,
            enforce_eager = True,
            max_num_batched_tokens = 1024,
            max_num_seqs = 1,
            num_delta_net_cache_slots = 8,
            num_kvcache_blocks = 16,
        )
        llm.model_runner.raw_logits_for_debug.clear()
        llm.generate([tokens_a[: 500]], sampling_params)
        f = "./logits/baseline.pt"

    ##### round 2 #####
    if test_round == 2:
        llm = LLM(
            model_path,
            enforce_eager = True,
            max_num_batched_tokens = 128,
            max_num_seqs = 2,
            num_delta_net_cache_slots = 8,
            num_kvcache_blocks = 16,
        )
        llm.model_runner.raw_logits_for_debug.clear()
        llm.generate([
            tokens_a[:500],
            tokens_b[:500],
        ], sampling_params)
        f = "./logits/mixed.pt"

    ##### round 3 #####
    if test_round == 3:
        llm = LLM(
            model_path,
            enforce_eager = True,
            max_num_batched_tokens = 128,
            max_num_seqs = 3,
            num_delta_net_cache_slots = 16,
            num_kvcache_blocks = 32,
        )
        llm.model_runner.raw_logits_for_debug.clear()
        llm.generate([
            tokens_shared[:800],
        ], sampling_params)
        llm.generate([
            tokens_shared[:850],
            tokens_shared[:900],
            tokens_b[:500],
        ], sampling_params)
        f = "./logits/prefix_cache.pt"

    ##### round 4 #####
    if test_round == 4:
        llm = LLM(
            model_path,
            enforce_eager = True,
            max_num_batched_tokens = 128,
            max_num_seqs = 2,
            num_delta_net_cache_slots = 6,
            num_kvcache_blocks = 5,
        )
        llm.model_runner.raw_logits_for_debug.clear()
        llm.generate([
            tokens_a[:500],
            tokens_b[:500],
        ], sampling_params)
        f = "./logits/preemption.pt"

    check_cache_manager(llm)
    print(len(llm.model_runner.raw_logits_for_debug))
    torch.save(llm.model_runner.raw_logits_for_debug, f)

def test_ckpt_eviction():
    model_path = snapshot_download(
        repo_id="Qwen/Qwen3.5-0.8B",
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )

    llm = LLM(
        model_path,
        enforce_eager=True,
        max_num_batched_tokens=128,
        max_num_seqs = 3,
        num_delta_net_cache_slots = 3,
        num_kvcache_blocks = 8,
    )

    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=5,
        ignore_eos=True,
    )
    # 首先建立一个 checkpoint
    llm.generate(["1" * 300], sampling_params)
    check_cache_manager(llm)

    # 两个请求共享前缀，第三个请求迫使 checkpoint 被驱逐
    llm.generate([
        "1" * 256 + "2" * 64,
        "1" * 256 + "3" * 64,
        "4" * 100,
    ], sampling_params)

    check_cache_manager(llm)


if __name__ == "__main__":
    main()