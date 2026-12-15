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