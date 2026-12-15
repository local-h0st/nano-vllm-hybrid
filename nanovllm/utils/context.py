from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool | None = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    delta_net_cache_slot_ids: torch.Tensor | None = None
    is_warmup: bool = False # just used for profiler
    num_decode_tokens: int = 0

@dataclass(slots=True)
class ContextMixed:
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    delta_net_cache_slot_ids: torch.Tensor | None = None
    is_warmup: bool = False # just used for profiler
    num_decode_tokens: int = 0
    prefill_block_tables: torch.Tensor | None = None
    decode_block_tables: torch.Tensor | None = None


_CONTEXT = Context()
_CONTEXT_MIXED = ContextMixed()


def get_context():
    import dbg
    if dbg._USE_MIXED_SCHEDULE:
        return _CONTEXT_MIXED
    else:
        return _CONTEXT

def reset_context():
    global _CONTEXT, _CONTEXT_MIXED
    _CONTEXT = Context()
    _CONTEXT_MIXED = ContextMixed()



def set_context(
        is_prefill=None,
        cu_seqlens_q=None, cu_seqlens_k=None,
        max_seqlen_q=0, max_seqlen_k=0,
        slot_mapping=None,
        context_lens=None,
        block_tables=None,
        delta_net_cache_slot_ids=None,
        is_warmup=False,
        num_decode_tokens=0,
        prefill_block_tables=None,
        decode_block_tables=None,
):
    import dbg
    if dbg._USE_MIXED_SCHEDULE:
        global _CONTEXT_MIXED
        _CONTEXT_MIXED = ContextMixed(
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            delta_net_cache_slot_ids=delta_net_cache_slot_ids,
            is_warmup=is_warmup,
            num_decode_tokens=num_decode_tokens,
            prefill_block_tables=prefill_block_tables,
            decode_block_tables=decode_block_tables,
        )
    else:
        global _CONTEXT
        _CONTEXT = Context(
            is_prefill,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            slot_mapping,
            context_lens,
            block_tables,
            delta_net_cache_slot_ids,
            is_warmup
        )
