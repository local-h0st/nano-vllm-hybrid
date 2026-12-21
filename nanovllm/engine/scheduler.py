from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.slot_manager import SlotManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.slot_manager = SlotManager(config.num_delta_net_cache_slots) if config.hf_config.model_type=="qwen3_5_text" else None
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule_state_ckpts(self, seqs: list[Sequence]):
        for seq in seqs:
            cached_length = seq.num_cached_tokens
            so_far_length = seq.num_scheduled_tokens + seq.num_cached_tokens

            step = ((seq.num_prompt_tokens + seq.block_size - 1) // seq.block_size + 1) // 2
            assert step > 0
            if seq.is_prefill:
                scheduled_positions = [step, step * 2]  # 是个数不是下标
                for n in scheduled_positions:
                    if cached_length < n * seq.block_size <= so_far_length:
                        self.slot_manager.may_allocate_state_ckpt_slot(seq, align_kv_block_id=n-1)
            else:   # decode
                num_cached_full_kv_blocks = cached_length // seq.block_size
                num_so_far_full_kv_blocks = so_far_length // seq.block_size
                if so_far_length % seq.block_size == 0:
                    assert num_cached_full_kv_blocks == num_so_far_full_kv_blocks - 1
                    last_scheduled, _ = seq.last_state_ckpt_idx()
                    if last_scheduled is None:
                        self.slot_manager.may_allocate_state_ckpt_slot(seq, align_kv_block_id=-1)
                    else:
                        if num_so_far_full_kv_blocks - last_scheduled > step:
                            self.slot_manager.may_allocate_state_ckpt_slot(seq, align_kv_block_id=-1)

    def schedule_mixed(self) -> list[Sequence]:    # decode 优先，和 vllm 保持一致
        scheduled_seqs = []
        num_batched_tokens = 0

        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_batched_tokens += 1
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                self.slot_manager.may_extend_state_ckpts(seq) if self.slot_manager else None
                scheduled_seqs.append(seq)
        if scheduled_seqs:
            self.running.extendleft(reversed(scheduled_seqs))

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            seq = self.waiting[0]
            if not seq.block_table: # new prefill 一次直接把全部长度所需要的 Block 直接分配好，而不是按需分配，简化管理
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1 or (self.slot_manager and not self.slot_manager.can_allocate()):
                    break
                self.block_manager.allocate(seq, num_cached_blocks)
                if self.slot_manager:
                    self.slot_manager.allocate_slot(seq)
                    self.slot_manager.may_extend_state_ckpts(seq)
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:   # chunked prefill part
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        self.schedule_state_ckpts(scheduled_seqs) if self.slot_manager else None

        return scheduled_seqs

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                if self.slot_manager:   # models that have liner attention
                    assert seq.delta_net_cache_slot_id == -1
                    if not self.slot_manager.can_allocate():
                        break
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                if self.slot_manager:
                    self.slot_manager.allocate_slot(seq)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        import dbg
        dbg.d(preempt=seq.seq_id)

        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.slot_manager.deallocate_slot(seq) if self.slot_manager else None
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                if self.slot_manager:
                    self.slot_manager.deallocate_slot(seq)
                self.running.remove(seq)



    def postprocess_mixed(self, seqs: list[Sequence], token_ids: list[int]):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:   # chunked prefill
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                if self.slot_manager:
                    self.slot_manager.deallocate_slot(seq)
                    self.slot_manager.deallocate_state_ckpt_slots(seq)
                self.running.remove(seq)
