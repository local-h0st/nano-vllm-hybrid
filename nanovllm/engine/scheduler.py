from collections import deque
from itertools import chain
from nanovllm.config import Config
from nanovllm.engine.cache_manager import CacheManager
from nanovllm.engine.sequence import Sequence, SequenceStatus, SeqStateCkptStatus
from nanovllm.engine.state_ckpt_strategy import choose_evict_ckpt_slot, schedule_seqs_ckpts


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.has_gdn = True if config.hf_config.model_type=="qwen3_5_text" else False
        self.cache_manager = CacheManager(config.num_kvcache_blocks, config.kvcache_block_size, config.num_delta_net_cache_slots, self.has_gdn)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)


    def do_schedule_state_ckpts(self, seqs: list[Sequence], plans: list[list[int]]):
        for seq, plan in zip(seqs, plans):
            for idx in plan:    # TODO 逻辑还可以统一
                if seq.is_prefill:
                    if seq.num_cached_tokens < (idx + 1) * seq.block_size <= seq.num_scheduled_tokens + seq.num_cached_tokens:
                        if seq.state_ckpts[idx] >= 0:
                            continue
                        self.cache_manager.schedule_seq_state_ckpt(seq, idx)
                else:
                    self.cache_manager.schedule_seq_state_ckpt(seq, idx)


    def do_evict_ckpt_slot(self, target_slot):
        # 把所有持有这个 slot 的 seq 全部不持有就行了，清空的操作放在 _allocate 里面的
        for seq in chain(self.running, self.waiting):
            if target_slot in seq.state_ckpts:
                self.cache_manager.deallocate_seq_state_ckpt(seq, seq.state_ckpts.index(target_slot))
        assert target_slot in self.cache_manager.free_slot_ids and self.cache_manager.slot_ref_count[target_slot] == 0

    def schedule_mixed(self) -> list[Sequence]:    # decode 优先，和 vllm 的逻辑保持一致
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
                ok, num_cached_blocks, num_real_hit_blocks = self.cache_manager.block_can_allocate_and_cache_hit(seq)
                if not ok:
                    break
                ok  = self.cache_manager.can_allocate_slot_id()
                if not ok:
                    # evict 掉某个 sequence 的 ckpts，允许新 prefill 的正常推进。在这里还没有计划各个 seq 这一轮的 state ckpts，所以拿到的都是真实有效的 ckpts
                    target_slot = choose_evict_ckpt_slot(self.running, self.waiting)
                    assert target_slot >= 0
                    self.do_evict_ckpt_slot(target_slot)
                assert self.cache_manager.can_allocate_slot_id()
                self.cache_manager.prefill_allocate(seq, num_cached_blocks, num_real_hit_blocks)
            num_tokens = seq.num_tokens - seq.num_cached_tokens
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if self.has_gdn:
            plans = schedule_seqs_ckpts(scheduled_seqs)
            self.do_schedule_state_ckpts(scheduled_seqs, plans)

        return scheduled_seqs


    def preempt(self, seq: Sequence):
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
