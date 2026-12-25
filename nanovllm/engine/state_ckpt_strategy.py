from collections import deque

from nanovllm.engine.sequence import Sequence


def choose_evict_ckpt_slot(running_seqs: deque[Sequence], waiting_seqs: deque[Sequence]) -> int:
    ckpt_slots = []
    protected_slots = []
    for seq in running_seqs:
        ckpt_slots.extend([slot for slot in seq.state_ckpts if slot >= 0])
        if seq.delta_net_cache_slot_id_copy_from >= 0 and seq.delta_net_cache_has_reset == False:
            protected_slots.append(seq.delta_net_cache_slot_id_copy_from)   # 刚完成 prefill 的会直接进入 running 队列
    for seq in waiting_seqs:
        if seq.delta_net_cache_slot_id_copy_from >= 0 and seq.delta_net_cache_has_reset == False:
            protected_slots.append(seq.delta_net_cache_slot_id_copy_from)
    ckpt_slots = set(ckpt_slots)
    protected_slots = set(protected_slots)

    can_evict = ckpt_slots - protected_slots
    return next(iter(can_evict))

def schedule_seqs_ckpts(seqs: list[Sequence]) -> list[list[int]]:
    plans = []
    for seq in seqs:
        plan = []

        cached_length = seq.num_cached_tokens
        so_far_length = seq.num_cached_tokens + seq.num_scheduled_tokens
        step = ((seq.num_prompt_tokens + seq.block_size - 1) // seq.block_size + 1) // 2
        assert step > 0

        if seq.is_prefill:
            plan.extend([step - 1, step * 2 - 1])
        else:  # decode
            num_cached_full_kv_blocks = cached_length // seq.block_size
            num_so_far_full_kv_blocks = so_far_length // seq.block_size
            if so_far_length % seq.block_size == 0:
                assert num_cached_full_kv_blocks == num_so_far_full_kv_blocks - 1
                last_scheduled, _ = seq.last_state_ckpt_idx()
                if last_scheduled is not None and num_so_far_full_kv_blocks - last_scheduled < step:
                    pass
                else:
                    plan.append(num_so_far_full_kv_blocks - 1)

        plans.append(plan)
    return plans
