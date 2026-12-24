from collections import deque

import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence, SeqStateCkptStatus
from nanovllm.engine.slot_manager import SlotManager


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []



class CacheManager:
    def __init__(self, num_blocks: int, block_size: int, num_slots: int, need_slot_manager=False):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

        self.hash_table: dict[int, tuple[int, int]] = dict()

        self.slot_manager: SlotManager | None = SlotManager(num_slots) if need_slot_manager else None


    def deallocate(self, seq: Sequence) -> None:    # preempt() postprocess_mixed() 语义应当一致
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_kv_block_id(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
        if self.slot_manager:
            self._decrease_slot_id_ref(seq.delta_net_cache_slot_id)
            seq.delta_net_cache_slot_id = -1
            seq.delta_net_cache_has_reset = False
            seq.delta_net_cache_slot_id_copy_from = -1
            seq.num_kv_only_tokens = 0

            for i, slot in enumerate(seq.state_ckpts):
                if slot >= 0:
                    self._decrease_slot_id_ref(slot)
            seq.state_ckpts = []



    def may_extend(self, seq: Sequence) -> None:    # schedule_mixed(), only in decode stage.
        if len(seq) % seq.block_size == 1:
            seq.block_table.append(self._allocate_new_kv_block_id())
        if self.slot_manager:
            assert seq.num_blocks == len(seq.block_table)
            for i in range(len(seq.state_ckpts), len(seq.block_table)):
                real_block_id = seq.block_table[i]
                block = self.blocks[real_block_id]
                if block.hash in self.hash_table:
                    state_ckpt_slot = self.hash_table[block.hash][-1]
                    seq.state_ckpts.append(state_ckpt_slot)
                    if state_ckpt_slot >= 0:
                        self.slot_manager.slot_ref_count[state_ckpt_slot] += 1
                        if state_ckpt_slot in self.slot_manager.free_slot_ids:
                            self.slot_manager.free_slot_ids.remove(state_ckpt_slot)
                            self.slot_manager.used_slot_ids.add(state_ckpt_slot)
                else:
                    seq.state_ckpts.append(SeqStateCkptStatus.UNPLANNED)

            # 为什么这玩意在这里而不在 sequence 里呢？但是在 seq 也不对呀，这个应该是在 slot manager 里面的呀，所以也就是说 state_ckpts不应该是 seq 的属性
            # 但是语义上来说确实是应该让 slot manager 去管理每个 seq 的 ckpt
            # 因为目前这个是直接预先写死分配的，而且这个确实应该是 seq 的属性，但是 seq 的生命周期不应该和当前创建的 ckpt 绑定，，

    def can_allocate_and_cache_hit(self, seq: Sequence) -> tuple[bool, int, int]:  # schedule_mixed()
        assert self.slot_manager is not None
        # only in prefill stage.
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        num_real_hit_blocks = 0
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id, ckpt_slot_id = self.hash_table.get(h, (-1, -1))
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
            if ckpt_slot_id >= 0:
                num_real_hit_blocks = num_cached_blocks
        if len(self.free_block_ids) < num_new_blocks:
            num_cached_blocks = -1
            num_real_hit_blocks = -1
            return False, num_cached_blocks, num_real_hit_blocks
        # num_real_hit_blocks <= num_cached_blocks, 两者中间的差值是只缓存了 kv cache 但是缺少 gdn 状态的 blocks
        # num_new_blocks 认为这部分 blocks 是能利用的 TODO 而这部分差值会在 block manager 的 allocate() 中直接丢失
        return self.slot_manager.can_allocate(), num_cached_blocks, num_real_hit_blocks
        # TODO 应该考虑 evict 掉某个 sequence 的 ckpts，因为现在这样会影响新 prefill 的正常推进，现在新 prefill 会阻塞


    def prefill_allocate(self, seq: Sequence, num_cached_blocks: int, num_real_hit_blocks: int) -> None:   # schedule_mixed(), only in prefill stage. Not chunked
        # 先组装 block table
        assert not seq.block_table
        h = -1
        real_hit_hash = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            if i == num_real_hit_blocks -1:
                real_hit_hash = h
            real_block_id = self.hash_table[h][0]
            real_block = self.blocks[real_block_id]
            if real_block_id in self.used_block_ids:
                real_block.ref_count += 1
            else:
                real_block.ref_count = 1
                self.free_block_ids.remove(real_block_id)
                self.used_block_ids.add(real_block_id)
            seq.block_table.append(real_block_id)

        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_new_kv_block_id())


        if self.slot_manager:
            # 在分配 delta_net_cache_slot_id 的时候，分配出去的这个 slot 必须是干净的
            # 这个 slot 存储的是这个 seq 往下递推 state，seq 会一直更新它
            # 因此这个 slot 不应该在 hash 表中存在，因为 hash 表记录的 slot 的含义是一个不会改变的 ckpt
            # 别的不说，单从这一点上就应该确保 hash 表里面没有这个新分配的 slot
            # 先保证 delta_net_cache_slot_id 正常分配，优先级更高
            assert seq.delta_net_cache_slot_id == -1 and self.slot_manager.can_allocate()
            if num_real_hit_blocks > 0:
                _, ref_slot_id = self.hash_table.get(real_hit_hash) # 在 _allocate_new_slot_id 让索引失效之前先查出来
                seq.delta_net_cache_slot_id = self._allocate_new_slot_id()
                if seq.delta_net_cache_slot_id == ref_slot_id:
                    seq.delta_net_cache_has_reset = True
                    seq.delta_net_cache_slot_id_copy_from = -1
                else:
                    seq.delta_net_cache_has_reset = False
                    seq.delta_net_cache_slot_id_copy_from = ref_slot_id
            else:
                seq.delta_net_cache_slot_id = self._allocate_new_slot_id()
                seq.delta_net_cache_has_reset = False
                seq.delta_net_cache_slot_id_copy_from = -1



            # 再组装 state_ckpts
            assert len(seq.state_ckpts) == 0
            assert len(seq.block_table) == seq.num_blocks
            for i in range(len(seq.state_ckpts), num_real_hit_blocks):  # TODO 总感觉这里的逻辑是散装的，应该需要封装起来
                real_block = self.blocks[seq.block_table[i]]
                assert real_block.hash in self.hash_table
                _, state_ckpt_slot_id = self.hash_table.get(real_block.hash)
                if state_ckpt_slot_id >= 0:
                    if state_ckpt_slot_id in self.slot_manager.free_slot_ids:
                        assert state_ckpt_slot_id not in self.slot_manager.used_slot_ids
                        assert self.slot_manager.slot_ref_count[state_ckpt_slot_id] == 0
                        self.slot_manager.free_slot_ids.remove(state_ckpt_slot_id)
                        self.slot_manager.used_slot_ids.add(state_ckpt_slot_id)
                    self.slot_manager.slot_ref_count[state_ckpt_slot_id] += 1
                    seq.state_ckpts.append(state_ckpt_slot_id)
                else:
                    seq.state_ckpts.append(SeqStateCkptStatus.UNPLANNED)
            for i in range(num_real_hit_blocks, num_cached_blocks):
                real_block = self.blocks[seq.block_table[i]]
                assert real_block.hash in self.hash_table
                # 这些 block 的语义是 kv only hit，所以这些 block 在 hash 表中的 slot 应该是非法的
                block_id, slot_id = self.hash_table.get(real_block.hash)
                assert slot_id in [SeqStateCkptStatus.UNPLANNED, SeqStateCkptStatus.FAILED]
                seq.state_ckpts.append(SeqStateCkptStatus.UNPLANNED)
            for i in range(num_cached_blocks, len(seq.block_table)):
                real_block = self.blocks[seq.block_table[i]]
                assert real_block.hash not in self.hash_table
                seq.state_ckpts.append(SeqStateCkptStatus.UNPLANNED)


        # 最后更新 seq 属性
        seq.num_cached_tokens = num_real_hit_blocks * seq.block_size
        seq.num_kv_only_tokens = (num_cached_blocks - num_real_hit_blocks) * seq.block_size
        # print(f"seq {seq.seq_id} delta_net_cache_slot_id {seq.delta_net_cache_slot_id}")
        # print(f"used slot ids: {self.slot_manager.used_slot_ids}")



    def try_allocate(self): # TODO 合并 can allocate 和 allocate
        pass



    def hash_blocks(self, seq: Sequence):   # postprocess_mixed()
        start = seq.num_cached_tokens // seq.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // seq.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block = self.blocks[seq.block_table[i]]
            block.update(h, token_ids)

            slot_id = (
                self.hash_table[h][-1] if h in self.hash_table and self.hash_table[h][-1]>= 0 else seq.state_ckpts[i]
            ) if self.slot_manager else -10086
            self.hash_table[h] = (block.block_id, slot_id)

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()




    ######## slot related ########

    def _allocate_new_slot_id(self) -> int:
        slot_id = self.slot_manager.free_slot_ids.popleft() # TODO 应该优先分配 hash 表中没有记录的 slot id，这样可以活的更久一点，前缀命中的概率更高

        for h, (block_id, state_ckpt_slot_id) in self.hash_table.items():
            if slot_id == state_ckpt_slot_id:
                self.hash_table[h] = (block_id, -1)

        self.slot_manager.used_slot_ids.add(slot_id)
        assert self.slot_manager.slot_ref_count[slot_id] == 0
        self.slot_manager.slot_ref_count[slot_id] += 1
        return slot_id

    def schedule_seq_state_ckpt(self, seq: Sequence, align_kv_block_id: int):
        slot_id = self._allocate_new_slot_id() if self.slot_manager.can_allocate() else SeqStateCkptStatus.FAILED
        seq.state_ckpts[align_kv_block_id] = slot_id

    def _decrease_slot_id_ref(self, slot_id) -> int:
        assert slot_id >= 0
        assert self.slot_manager.slot_ref_count[slot_id] > 0
        assert slot_id in self.slot_manager.used_slot_ids
        self.slot_manager.slot_ref_count[slot_id] -= 1
        if self.slot_manager.slot_ref_count[slot_id] == 0:
            self.slot_manager.used_slot_ids.remove(slot_id)
            self.slot_manager.free_slot_ids.append(slot_id)



    ######## kv block related ########

    def kv_block_can_append(self, seq: Sequence) -> bool:  # schedule_mixed()
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def _allocate_new_kv_block_id(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_table.get(block.hash)[0] == block_id:
            del self.hash_table[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_kv_block_id(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)
