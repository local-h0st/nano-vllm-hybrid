from collections import deque

from nanovllm.engine.sequence import Sequence

# Delta Net Cache Slot Manager

class SlotManager:
    def __init__(self, num_slots: int):
        self.free_slot_ids: deque[int] = deque(range(num_slots))

    def can_allocate(self) -> bool:
        return True if self.free_slot_ids else False

    def allocate_slot(self, seq: Sequence):
        assert self.can_allocate() and seq.delta_net_cache_slot_id == -1
        slot_id = self.free_slot_ids.popleft()
        seq.delta_net_cache_slot_id = slot_id
        seq.delta_net_cache_has_reset = False

    def deallocate_slot(self, seq: Sequence):
        assert seq.delta_net_cache_slot_id != -1
        self.free_slot_ids.append(seq.delta_net_cache_slot_id)
        seq.delta_net_cache_slot_id = -1
        seq.delta_net_cache_has_reset = False

    def may_allocate_state_ckpt_slot(self, seq: Sequence, align_kv_block_id: int) -> bool:
        slot_id = self.free_slot_ids.popleft() if self.can_allocate() else -1
        seq.state_ckpts[align_kv_block_id] = slot_id

        from dbg import d
        d(msg=f"{seq.seq_id} get ckpt slot id {slot_id}, align_kv_block_id={align_kv_block_id}.")


    def deallocate_state_ckpt_slots(self, seq: Sequence):
        for i, slot in enumerate(seq.state_ckpts):
            if slot >= 0:
                self.free_slot_ids.append(slot)
                seq.state_ckpts[i] = -1
                from dbg import d
                d(msg=f"{seq.seq_id} release state ckpt, slot id {slot} is freed.")


    def may_extend_state_ckpts(self, seq: Sequence):
        while len(seq.state_ckpts) < seq.num_blocks:    # 可以优化逻辑
            seq.state_ckpts.append(-2)
