import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.models.qwen3_5 import Qwen35ForCausalLM
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model, load_model_qwen3_5
from loguru import logger


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.raw_logits_for_debug = []
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        if self.config.hf_config.model_type == "qwen3":
            self.model = Qwen3ForCausalLM(hf_config)
            load_model(self.model, config.model)
        elif self.config.hf_config.model_type == "qwen3_5_text":
            self.model = Qwen35ForCausalLM(hf_config)
            load_model_qwen3_5(self.model, config.model)
        else:
            raise f"unsupported model type {self.config.hf_config.model_type}"
        self.sampler = Sampler()
        self.allocate_delta_net_cache() # must before warmup model and allocate kv cache
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for i, seq in enumerate(seqs):
            seq.num_scheduled_tokens = seq_len
            seq.delta_net_cache_slot_id = i

        import dbg
        dbg.d(num_seqs=num_seqs)
        if dbg._USE_MIXED_SCHEDULE:
            self.run_mixed(seqs)
        else:
            self.run(seqs, True)

        torch.cuda.empty_cache()
        logger.info("warm up model successfully.")

    def allocate_delta_net_cache(self):
        # kv cache 要缩减一点，分给 delta_net_cache，我只要先 allocate_delta_net_cache，再 allocate kv cache 就行了，代码都不用改
        torch.cuda.empty_cache()    # release segment before allocate
        config = self.config
        hf_config = config.hf_config

        num_delta_net_layers = hf_config.layer_types.count("linear_attention")
        max_num_seqs = config.max_num_seqs

        linear_num_key_heads = hf_config.linear_num_key_heads
        linear_num_value_heads = hf_config.linear_num_value_heads
        linear_key_head_dim = hf_config.linear_key_head_dim
        linear_value_head_dim = hf_config.linear_value_head_dim

        linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim
        qkv_size = 2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim

        config.num_delta_net_cache_slots = max(max_num_seqs, config.num_delta_net_cache_slots)
        import dbg
        dbg.d(num_delta_net_cache_slots=config.num_delta_net_cache_slots)

        self.delta_net_cache = [
            torch.empty(
                num_delta_net_layers,
                config.num_delta_net_cache_slots,
                linear_conv_kernel_dim - 1,
                qkv_size,
                dtype=hf_config.dtype
            ),
            torch.empty(
                num_delta_net_layers,
                config.num_delta_net_cache_slots,
                linear_num_value_heads,
                linear_key_head_dim,
                linear_value_head_dim,
                dtype=torch.float32
            ),
        ]

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "conv1d_cache") and hasattr(module, "recurrent_state_cache"):
                module.conv1d_cache = self.delta_net_cache[0][layer_id]
                module.recurrent_state_cache = self.delta_net_cache[1][layer_id]
                layer_id += 1

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        if hf_config.model_type == "qwen3_5_text":
            num_full_attn_layers = hf_config.layer_types.count("full_attention")
        else:
            num_full_attn_layers = hf_config.num_hidden_layers
        block_bytes = 2 * num_full_attn_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        if config.num_kvcache_blocks == -1:
            config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        else:
            assert config.num_kvcache_blocks > 0

        import dbg
        dbg.d(
            num_kvcache_blocks=config.num_kvcache_blocks,
            gpu_memory_utilization=config.gpu_memory_utilization,
            block_bytes_MB=block_bytes / (1024 * 1024),
            cuda_free=free / (1024 ** 2),
            cuda_total=total / (1024 ** 2),
            cuda_used=used / (1024 ** 2),
            memory_summary__n=torch.cuda.memory_summary()
        )

        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, num_full_attn_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]) -> torch.Tensor | None:
        max_len = max(len(seq.block_table) for seq in seqs)
        if max_len == 0:
            return None
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        delta_net_cache_slot_ids = []
        is_warmup = False
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            delta_net_cache_slot_ids.append(seq.delta_net_cache_slot_id)
            if seq.delta_net_cache_slot_id != -1 and not seq.delta_net_cache_has_reset:
                self.delta_net_cache[0][:, seq.delta_net_cache_slot_id, ...].zero_()
                self.delta_net_cache[1][:, seq.delta_net_cache_slot_id, ...].zero_()
                seq.delta_net_cache_has_reset = True
            if not seq.block_table:    # warmup
                is_warmup = True
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        if set(delta_net_cache_slot_ids) == (-1):
            delta_net_cache_slot_ids = None
        else:
            delta_net_cache_slot_ids = torch.tensor(delta_net_cache_slot_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables, delta_net_cache_slot_ids, is_warmup)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        delta_net_cache_slot_ids = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
            delta_net_cache_slot_ids.append(seq.delta_net_cache_slot_id)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        if set(delta_net_cache_slot_ids) == (-1):
            delta_net_cache_slot_ids = None
        else:
            delta_net_cache_slot_ids = torch.tensor(delta_net_cache_slot_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables, delta_net_cache_slot_ids=delta_net_cache_slot_ids)
        return input_ids, positions

    def prepare_forward_mixed(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        delta_net_cache_slot_ids = []
        is_warmup = False
        state_checkpoint_slot_mapping = []
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            if not seq.is_prefill:
                assert seq.num_cached_tokens == seq.num_tokens - 1
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            delta_net_cache_slot_ids.append(seq.delta_net_cache_slot_id)
            if seq.delta_net_cache_slot_id != -1 and not seq.delta_net_cache_has_reset:
                assert seq.is_prefill
                if seq.delta_net_cache_slot_id_copy_from >= 0:
                    self.delta_net_cache[0][:, seq.delta_net_cache_slot_id, ...] = self.delta_net_cache[0][:, seq.delta_net_cache_slot_id_copy_from, ...]
                    self.delta_net_cache[1][:, seq.delta_net_cache_slot_id, ...] = self.delta_net_cache[1][:, seq.delta_net_cache_slot_id_copy_from, ...]
                else:
                    self.delta_net_cache[0][:, seq.delta_net_cache_slot_id, ...].zero_()
                    self.delta_net_cache[1][:, seq.delta_net_cache_slot_id, ...].zero_()
                seq.delta_net_cache_has_reset = True
            # 准备两个 slot mapping
            seq_state_ckpt_slot_mapping = [-1 for _ in range(seq.num_scheduled_tokens)]
            if not seq.block_table:    # warmup 因为这个时候还没有分配 kv block，需要测峰值显存，所以不能往下走
                is_warmup = True
            else:   # 正常 prefill 和 decode，构造每个 token 需要的 kv slot 列表
                start_block = start // self.block_size
                end_block = (end + self.block_size - 1) // self.block_size
                for i in range(start_block, end_block): # 把所有 scheduled 的 tokens 需要写入的 kv cache slots 全部列出来
                    slot_start = seq.block_table[i] * self.block_size + start % self.block_size if i == start_block else seq.block_table[i] * self.block_size   # page base addr + offset
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size if i == end_block - 1 else seq.block_table[i] * self.block_size + self.block_size

                    mapping = list(range(slot_start, slot_end))
                    if seq.is_prefill:
                        if seq.num_kv_only_tokens != 0:
                            assert (seq.num_kv_only_tokens + seq.num_cached_tokens) % self.block_size == 0
                            last_kv_only_block = (seq.num_kv_only_tokens + seq.num_cached_tokens) // self.block_size - 1
                            if i <= last_kv_only_block:
                                mapping = [-1 for _ in range(slot_start, slot_end)]
                    slot_mapping.extend(mapping)

                    if seq.state_ckpts[i] >= 0:
                        idx = (i + 1) * seq.block_size - 1 - seq.num_cached_tokens
                        if idx >= seq.num_scheduled_tokens:    # 说明这是最后一个 kv block 且没填满
                            break
                        seq_state_ckpt_slot_mapping[idx] = seq.state_ckpts[i]   # dgn 在算完这个 token 之后应该把状态存到这个槽里面
                    else:
                        continue
            state_checkpoint_slot_mapping.extend(seq_state_ckpt_slot_mapping)

        block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        state_checkpoint_slot_mapping = torch.tensor(state_checkpoint_slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        delta_net_cache_slot_ids = None if set(delta_net_cache_slot_ids) == {-1} else torch.tensor(
            delta_net_cache_slot_ids,
            dtype=torch.int32,
            pin_memory=True
        ).cuda(non_blocking=True)
        set_context(
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            delta_net_cache_slot_ids=delta_net_cache_slot_ids,
            is_warmup=is_warmup,
            block_tables=block_tables,
            state_checkpoint_slot_mapping=state_checkpoint_slot_mapping
        )

        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def run_model_mixed(self, input_ids: torch.Tensor, positions: torch.Tensor):
        return self.model.compute_logits_mixed(self.model(input_ids, positions))

    def run_mixed(self, seqs: list[Sequence]) -> list[int]:
        input_ids, positions = self.prepare_forward_mixed(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model_mixed(input_ids, positions)
        self.record_raw_logits(seqs, logits)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    def record_raw_logits(self, seqs: list[Sequence], logits: torch.Tensor):
        for seq, seq_logits in zip(seqs, logits):
            end = seq.num_cached_tokens + seq.num_scheduled_tokens
            if seq.is_prefill and end < seq.num_tokens:
                continue
            self.raw_logits_for_debug.append({
                "seq_id": seq.seq_id,
                "token_ids": seq.token_ids[:end],
                "logits": seq_logits.to(device="cpu", dtype=torch.float32)
            })



    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
