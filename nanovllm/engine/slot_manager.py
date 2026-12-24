from collections import deque

from nanovllm.engine.sequence import Sequence, SeqStateCkptStatus


# Delta Net Cache Slot Manager

class SlotManager:
    def __init__(self, num_slots: int):
        self.free_slot_ids: deque[int] = deque(range(num_slots))
        self.used_slot_ids: set[int] = set()    # 好像没有意义。。
        self.slot_ref_count = [0 for _ in range(num_slots)]


    def can_allocate(self) -> bool:
        return True if self.free_slot_ids else False


