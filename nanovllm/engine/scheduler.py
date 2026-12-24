from collections import deque

from nanovllm.config import Config
from nanovllm.engine.cache_manager import CacheManager
from nanovllm.engine.sequence import Sequence, SequenceStatus, SeqStateCkptStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.slot_manager import SlotManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        # self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # self.slot_manager = SlotManager(config.num_delta_net_cache_slots) if config.hf_config.model_type=="qwen3_5_text" else None
        self.has_gdn = True if config.hf_config.model_type=="qwen3_5_text" else False
        self.cache_manager = CacheManager(config.num_kvcache_blocks, config.kvcache_block_size, config.num_delta_net_cache_slots, self.has_gdn)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)


    def schedule_state_ckpts(self, seqs: list[Sequence]):   # TODO 多了 kv only 之后应该有问题
        for seq in seqs:
            cached_length = seq.num_cached_tokens
            so_far_length = seq.num_scheduled_tokens + seq.num_cached_tokens

            step = ((seq.num_prompt_tokens + seq.block_size - 1) // seq.block_size + 1) // 2
            assert step > 0
            if seq.is_prefill:
                scheduled_positions = [step, step * 2]  # 是个数不是下标
                print(f"seq {seq.seq_id} prefill scheduled positions: {scheduled_positions}")
                for n in scheduled_positions:
                    if cached_length < n * seq.block_size <= so_far_length:
                        self.cache_manager.schedule_seq_state_ckpt(seq, align_kv_block_id=n-1)
            else:   # decode
                num_cached_full_kv_blocks = cached_length // seq.block_size
                num_so_far_full_kv_blocks = so_far_length // seq.block_size
                if so_far_length % seq.block_size == 0:
                    assert num_cached_full_kv_blocks == num_so_far_full_kv_blocks - 1
                    last_scheduled, _ = seq.last_state_ckpt_idx()
                    align_kv_block_id = None
                    if last_scheduled is None:
                        align_kv_block_id = -1
                    else:
                        if num_so_far_full_kv_blocks - last_scheduled > step:
                            align_kv_block_id = -1
                    if align_kv_block_id is not None:
                        self.cache_manager.schedule_seq_state_ckpt(seq, align_kv_block_id=-1)

                        positions = [idx + 1 for idx, pos in enumerate(seq.state_ckpts) if pos >= 0]
                        print(f"seq {seq.seq_id} decode scheduled positions: {positions}")

    def schedule_mixed(self) -> list[Sequence]:    # decode 优先，和 vllm 保持一致
        scheduled_seqs = []
        num_batched_tokens = 0

        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            seq = self.running.popleft()
            while not self.cache_manager.kv_block_can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                assert seq.num_kv_only_tokens == 0
                num_batched_tokens += 1
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.cache_manager.may_extend(seq)
                scheduled_seqs.append(seq)
        if scheduled_seqs:
            self.running.extendleft(reversed(scheduled_seqs))

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            seq = self.waiting[0]
            if not seq.block_table: # new prefill 一次直接把全部长度所需要的 Block 直接分配好，而不是按需分配，简化管理, chunked prefill part 不用额外逻辑
                ok, num_cached_blocks, num_real_hit_blocks = self.cache_manager.can_allocate_and_cache_hit(seq)
                if not ok:
                    break
                self.cache_manager.prefill_allocate(seq, num_cached_blocks, num_real_hit_blocks)
            num_tokens = seq.num_tokens - seq.num_cached_tokens
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        self.schedule_state_ckpts(scheduled_seqs) if self.has_gdn else None


        from dbg import d
        for seq in scheduled_seqs:
            if seq.is_prefill:
                d(
                    msg=f"sequence id: {seq.seq_id} prefill={seq.is_prefill}",
                    scheduled=seq.num_scheduled_tokens,
                    cached=seq.num_cached_tokens,
                    only_kv=seq.num_kv_only_tokens,
                    has_reset=seq.delta_net_cache_has_reset,
                    copied_from=seq.delta_net_cache_slot_id_copy_from
                )
        d(msg=f"slot_ref_count: {self.cache_manager.slot_manager.slot_ref_count}")
        d(msg=f"used_slot_ids: {self.cache_manager.slot_manager.used_slot_ids}")


        return scheduled_seqs

    def preempt(self, seq: Sequence):
        import dbg
        dbg.d(preempt=seq.seq_id)

        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.cache_manager.deallocate(seq)
        self.waiting.appendleft(seq)


    def postprocess_mixed(self, seqs: list[Sequence], token_ids: list[int]):
        for seq, token_id in zip(seqs, token_ids):
            self.cache_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_kv_only_tokens = max(0, seq.num_kv_only_tokens - seq.num_scheduled_tokens)
            seq.num_scheduled_tokens = 0
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:   # chunked prefill
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.cache_manager.deallocate(seq)
                self.running.remove(seq)
