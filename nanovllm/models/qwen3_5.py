import loguru
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers.activations import ACT2FN
from collections.abc import Callable

from triton.language import tensor

from nanovllm.layers.attention import Attention
from transformers import AutoConfig, Qwen3_5TextConfig, ROPE_INIT_FUNCTIONS, dynamic_rope_update, AutoTokenizer
from nanovllm.utils.context import get_context

from torch import profiler
from torch.profiler import ProfilerActivity
from torch.profiler import record_function
import dbg

# gated delta net

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


class Qwen35RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = 1e-6
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))

        return hidden_states.to(input_dtype)


class Qwen35GatedDeltaNet(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            num_qk_heads: int,
            num_v_heads: int,
            head_dim: int,  # qwen 3.5-9B QKV head dims are the same
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_qk_heads = num_qk_heads
        self.num_v_heads = num_v_heads
        self.head_dim = head_dim

        self.qk_size = self.num_qk_heads * head_dim
        self.v_size = self.num_v_heads * self.head_dim

        # components
        self.in_proj_qkv = nn.Linear(self.hidden_size, 2 * self.qk_size + self.v_size, bias=False)
        # a and b are used to control different value heads' memory state
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.v_size, bias=False)

        conv1d_size = 2 * self.qk_size + self.v_size
        self.conv1d = nn.Conv1d(
            in_channels=conv1d_size,
            out_channels=conv1d_size,
            bias=False,
            kernel_size=4,
            groups=conv1d_size,
            padding=3,
        )

        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))


        self.norm = Qwen35RMSNormGated(self.head_dim)
        self.out_proj = nn.Linear(self.v_size, self.hidden_size, bias=False)

        self.conv1d_cache = None
        self.recurrent_state_cache = None


    def forward_the_first_version(
            self,
            hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert self.conv1d_cache is not None
        assert self.recurrent_state_cache is not None
        context = get_context()
        delta_net_cache_slot_ids = context.delta_net_cache_slot_ids
        t_len, _ = hidden_states.shape
        batch_size = len(context.cu_seqlens_q) - 1 if context.is_prefill else hidden_states.shape[0]

        qkv = self.in_proj_qkv(hidden_states)

        temp_qkv = []
        for batch_idx in range(batch_size):
            seq_qkv = qkv[context.cu_seqlens_q[batch_idx] : context.cu_seqlens_q[batch_idx + 1]]\
                if context.is_prefill else qkv[batch_idx : batch_idx + 1]   # shape [seq_len, qkv_h]
            seq_qkv = torch.cat(
                [
                    self.conv1d_cache[delta_net_cache_slot_ids[batch_idx]],
                    seq_qkv,
                ],
                dim=0,
            )
            self.conv1d_cache[delta_net_cache_slot_ids[batch_idx]] = seq_qkv[-3:]
            seq_qkv = F.conv1d(
                seq_qkv.transpose(-1, -2),
                self.conv1d.weight,
                padding=0,
                groups=self.conv1d.groups,
            )   # [h, seq_len]
            temp_qkv.append(seq_qkv)

        qkv = torch.cat(temp_qkv, dim=-1)  # [h, t]
        qkv = F.silu(qkv).transpose(-1, -2) # [t, h]
        q, k, v = qkv.float().split([self.qk_size, self.qk_size, self.v_size], dim=-1)
        q = q.unflatten(-1, (self.num_qk_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_qk_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_v_heads, self.head_dim))
        q = l2norm(q, dim=-1, eps=1e-6)  / (self.head_dim ** 0.5)   # qwen 的实现是这样的
        k = l2norm(k, dim=-1, eps=1e-6)

        a = self.in_proj_a(hidden_states)   # [t, num_v_heads]
        b = self.in_proj_b(hidden_states).sigmoid()

        rate = self.A_log.float().exp()           # 每个 V 头学到的衰减速率 [num_v_heads]
        step = F.softplus(a.float() + self.dt_bias)  # 当前 token 的衰减步长 [b, s, num_v_heads]
        g = -rate * step    # shape [t, num_v_heads]

        core_attn_out = torch.zeros(
            t_len,
            self.num_v_heads,
            self.head_dim,
            device=hidden_states.device,
            dtype=torch.float32,
        )

        # q, k, v shape [t, heads, head_dim]
        if context.is_prefill:
            for batch_idx in range(batch_size):
                delta_net_cache_slot_id = delta_net_cache_slot_ids[batch_idx]
                seq_start = context.cu_seqlens_q[batch_idx]
                seq_end = context.cu_seqlens_q[batch_idx + 1]
                seq_len = seq_end - seq_start
                for qk_idx in range(self.num_qk_heads):
                    q_head = q[seq_start:seq_end, qk_idx, :]
                    k_head = k[seq_start:seq_end, qk_idx, :]  # head shape [seq_len, head_dim]
                    how_many_v_heads_are_assigned_to_one_qk_head = self.num_v_heads // self.num_qk_heads
                    for v_idx in range(
                        how_many_v_heads_are_assigned_to_one_qk_head * qk_idx,
                        how_many_v_heads_are_assigned_to_one_qk_head * (qk_idx+1)
                    ):
                        v_head = v[seq_start:seq_end, v_idx, :]
                        for token_idx in range(seq_len):
                            q_vec = q_head[token_idx]
                            k_vec = k_head[token_idx] # shape [head_dim]
                            v_vec = v_head[token_idx]

                            last_recurrent_state = self.recurrent_state_cache[delta_net_cache_slot_id, v_idx]
                            decay = g[seq_start + token_idx, v_idx]
                            beta = b[seq_start + token_idx, v_idx]

                            last_recurrent_state = last_recurrent_state * decay.exp()
                            kv_mem = k_vec @ last_recurrent_state
                            delta = (v_vec - kv_mem) * beta
                            last_recurrent_state += torch.outer(k_vec, delta)

                            self.recurrent_state_cache[delta_net_cache_slot_id, v_idx] = last_recurrent_state
                            core_attn_out[seq_start + token_idx, v_idx] = q_vec @ last_recurrent_state

        else:
            for batch_idx in range(batch_size):
                delta_net_cache_slot_id = delta_net_cache_slot_ids[batch_idx]
                seq_start = batch_idx
                seq_end = batch_idx + 1
                seq_len = seq_end - seq_start
                for qk_idx in range(self.num_qk_heads):
                    q_head = q[seq_start:seq_end, qk_idx, :]
                    k_head = k[seq_start:seq_end, qk_idx, :]  # head shape [seq_len, head_dim]
                    how_many_v_heads_are_assigned_to_one_qk_head = self.num_v_heads // self.num_qk_heads
                    for v_idx in range(
                            how_many_v_heads_are_assigned_to_one_qk_head * qk_idx,
                            how_many_v_heads_are_assigned_to_one_qk_head * (qk_idx + 1)
                    ):
                        v_head = v[seq_start:seq_end, v_idx, :]
                        for token_idx in range(seq_len):
                            q_vec = q_head[token_idx]
                            k_vec = k_head[token_idx]  # shape [head_dim]
                            v_vec = v_head[token_idx]

                            last_recurrent_state = self.recurrent_state_cache[delta_net_cache_slot_id, v_idx]
                            decay = g[seq_start + token_idx, v_idx]
                            beta = b[seq_start + token_idx, v_idx]

                            last_recurrent_state = last_recurrent_state * decay.exp()
                            kv_mem = k_vec @ last_recurrent_state
                            delta = (v_vec - kv_mem) * beta
                            last_recurrent_state += torch.outer(k_vec, delta)

                            self.recurrent_state_cache[delta_net_cache_slot_id, v_idx] = last_recurrent_state
                            core_attn_out[seq_start + token_idx, v_idx] = q_vec @ last_recurrent_state

        z = self.in_proj_z(hidden_states).reshape(-1, self.head_dim)
        core_attn_out = core_attn_out.reshape(-1, self.head_dim)
        core_attn_out = self.norm(core_attn_out, z).reshape(t_len, -1)

        output = self.out_proj(core_attn_out.to(hidden_states.dtype))
        return output


    def forward_mixed_261225(
            self,
            hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert self.conv1d_cache is not None
        assert self.recurrent_state_cache is not None
        context = get_context()
        delta_net_cache_slot_ids = context.delta_net_cache_slot_ids
        t_len, _ = hidden_states.shape
        batch_size = len(context.cu_seqlens_q) - 1

        qkv = self.in_proj_qkv(hidden_states)


        temp_qkv = []
        for batch_idx in range(batch_size):
            seq_state_ckpt_mapping = context.state_checkpoint_slot_mapping[
                context.cu_seqlens_q[batch_idx]:
                context.cu_seqlens_q[batch_idx + 1]
            ]
            seq_qkv = qkv[
                context.cu_seqlens_q[batch_idx]:
                context.cu_seqlens_q[batch_idx + 1]
            ]
            seq_qkv = torch.cat(
                [
                    self.conv1d_cache[delta_net_cache_slot_ids[batch_idx]],
                    seq_qkv,
                ],
                dim=0,
            )   # shape [seq_len, qkv_h]
            self.conv1d_cache[delta_net_cache_slot_ids[batch_idx]] = seq_qkv[-3:]
            indices = (seq_state_ckpt_mapping >= 0).nonzero(as_tuple=True)[0]
            state_ckpt_slots = seq_state_ckpt_mapping[indices]
            for idx, state_ckpt_slot in zip(
                    indices.tolist(),
                    state_ckpt_slots.tolist(),
            ):
                self.conv1d_cache[state_ckpt_slot] = seq_qkv[idx + 1: idx + 4]  # 因为 seq_qkv 前面补了 3 的 cache

            seq_qkv = F.conv1d(
                seq_qkv.transpose(-1, -2),
                self.conv1d.weight,
                padding=0,
                groups=self.conv1d.groups,
            )  # [h, seq_len] TODO 感觉多维护一个变量指定从哪里开始读，然后 mod 3 循环是不是可以更优化一点性能？Ring Buffer 用 Triton 写吧
            temp_qkv.append(seq_qkv)

        qkv = torch.cat(temp_qkv, dim=-1)  # [h, t]
        qkv = F.silu(qkv).transpose(-1, -2)  # [t, h]
        q, k, v = qkv.float().split([self.qk_size, self.qk_size, self.v_size], dim=-1)
        q = q.unflatten(-1, (self.num_qk_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_qk_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_v_heads, self.head_dim))
        q = l2norm(q, dim=-1, eps=1e-6) / (self.head_dim ** 0.5)  # qwen 的实现是这样的
        k = l2norm(k, dim=-1, eps=1e-6)

        a = self.in_proj_a(hidden_states)  # [t, num_v_heads]
        b = self.in_proj_b(hidden_states).sigmoid()

        rate = self.A_log.float().exp()  # 每个 V 头学到的衰减速率 [num_v_heads]
        step = F.softplus(a.float() + self.dt_bias)  # 当前 token 的衰减步长 [b, s, num_v_heads]
        g = -rate * step  # shape [t, num_v_heads]
        g = g.exp()

        core_attn_out = torch.zeros(
            t_len,
            self.num_v_heads,
            self.head_dim,
            device=hidden_states.device,
            dtype=torch.float32,
        )

        # q, k, v shape [t, num_v_heads, 1, head_dim] 复制 N 份直接对应了 v 头，一次性直接补完 unsqueeze 为了下面方便计算 @ 时候更方便
        how_many_v_heads_are_assigned_to_one_qk_head = self.num_v_heads // self.num_qk_heads
        q = q.repeat_interleave(how_many_v_heads_are_assigned_to_one_qk_head, dim=1).unsqueeze(-2)
        k = k.repeat_interleave(how_many_v_heads_are_assigned_to_one_qk_head, dim=1).unsqueeze(-2)
        v = v.unsqueeze(-2)

        for batch_idx in range(batch_size):
            delta_net_cache_slot_id = delta_net_cache_slot_ids[batch_idx]
            seq_start = context.cu_seqlens_q[batch_idx]
            seq_end = context.cu_seqlens_q[batch_idx + 1]

            q_heads = q[seq_start: seq_end] # shape [seq_len, num_v_heads, 1, qk_head_dim]
            k_heads = k[seq_start: seq_end]
            v_heads = v[seq_start:seq_end]  # shape [seq_len, num_v_heads, 1, v_head_dim]
            last_recurrent_state = self.recurrent_state_cache[delta_net_cache_slot_id]  # shape [num_v_heads, k_head_dim, v_head_dim]
            state_ckpt_slots = context.state_checkpoint_slot_mapping[seq_start: seq_end]

            for token_idx in range(seq_end - seq_start):
                # [num_v_heads, 1, x_head_dim]
                q_vec = q_heads[token_idx]
                k_vec = k_heads[token_idx]
                v_vec = v_heads[token_idx]
                # decay beta shape [num_v_heads]
                decay = g[seq_start + token_idx]
                beta = b[seq_start + token_idx]

                last_recurrent_state = last_recurrent_state * decay.reshape(-1, 1, 1) # 自动广播
                kv_mem = k_vec @ last_recurrent_state   # [num_v_heads, 1, k_head_dim] @ [num_v_heads, k_head_dim, v_head_dim]
                delta = (v_vec - kv_mem) * beta.reshape(-1, 1, 1)  # shape [num_v_heads, 1, v_head_dim]
                last_recurrent_state += k_vec.transpose(-1, -2) @ delta
                core_attn_out[seq_start + token_idx] = (q_vec @ last_recurrent_state).squeeze(1)

                ckpt_slot = state_ckpt_slots[token_idx]
                if ckpt_slot >= 0:
                    self.recurrent_state_cache[ckpt_slot] = last_recurrent_state

            self.recurrent_state_cache[delta_net_cache_slot_id] = last_recurrent_state

        z = self.in_proj_z(hidden_states).reshape(-1, self.head_dim)
        core_attn_out = core_attn_out.reshape(-1, self.head_dim)
        core_attn_out = self.norm(core_attn_out, z).reshape(t_len, -1)

        output = self.out_proj(core_attn_out.to(hidden_states.dtype))
        return output


    def forward_mixed_261229(
            self,
            hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert self.conv1d_cache is not None
        assert self.recurrent_state_cache is not None
        context = get_context()
        delta_net_cache_slot_ids = context.delta_net_cache_slot_ids
        t_len, _ = hidden_states.shape
        batch_size = len(context.cu_seqlens_q) - 1
        assert len(delta_net_cache_slot_ids) == batch_size

        # 为了 batch 并行
        every_batch_length = torch.diff(context.cu_seqlens_q)
        every_batch_length_list = every_batch_length.tolist()
        state_ckpt_slots = pad_sequence(
            context.state_checkpoint_slot_mapping.split(every_batch_length_list, dim=0),
            batch_first=True,
            padding_value=-1,
        )
        # shape [batch_size, max_seq_len]

        qkv = self.in_proj_qkv(hidden_states)

        # 处理卷积，batch 并行
        with record_function("conv1d multi batch"):
            qkv_batched = pad_sequence(
                qkv.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=0,
            )
            qkv_batched = torch.cat(
                [
                    self.conv1d_cache[delta_net_cache_slot_ids],
                    qkv_batched,
                ], dim=1
            )   # shape [batch_size, max_seq_len + 3, qkv_h]

            # 保存 conv1d cache
            batch_idx = torch.arange(batch_size, device=every_batch_length.device).unsqueeze(1)  # shape [batch_size, 1]
            cache_idx = every_batch_length.unsqueeze(1) + torch.arange(3, device=every_batch_length.device) # 两者都广播到 [batch_size, 3]
            self.conv1d_cache[delta_net_cache_slot_ids] = qkv_batched[batch_idx, cache_idx]

            # 保存 conv1d ckpt
            batch_idx, cache_idx = (state_ckpt_slots >= 0).nonzero(as_tuple=True)   # 直接获取全部需要存的配对坐标
            cache_token_idx = cache_idx.unsqueeze(1) + torch.arange(1, 4, device=cache_idx.device)
            self.conv1d_cache[state_ckpt_slots[batch_idx, cache_idx]] = qkv_batched[batch_idx.unsqueeze(1), cache_token_idx]

            qkv_batched = F.conv1d(
                    qkv_batched.transpose(-1, -2),
                    self.conv1d.weight,
                    padding=0,
                    groups=self.conv1d.groups,
                )  # [batch_size, qkv_h, max_seq_len]
            temp = [qkv_batched[batch_idx, :, : seq_len] for batch_idx, seq_len in enumerate(every_batch_length_list)]
            qkv = torch.cat(temp, dim=-1)

        # TODO
        #  感觉这一版本还有很多能优化的，比如中间把 batch 拼回去，然后后面又拆成 batch
        #  或者说还不如下一个版本直接写 Triton 算了

        qkv = F.silu(qkv).transpose(-1, -2)  # [t, h]
        q, k, v = qkv.float().split([self.qk_size, self.qk_size, self.v_size], dim=-1)
        q = q.unflatten(-1, (self.num_qk_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_qk_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_v_heads, self.head_dim))
        q = l2norm(q, dim=-1, eps=1e-6) / (self.head_dim ** 0.5)  # qwen 的实现是这样的
        k = l2norm(k, dim=-1, eps=1e-6)

        a = self.in_proj_a(hidden_states)  # [t, num_v_heads]
        b = self.in_proj_b(hidden_states).sigmoid()

        rate = self.A_log.float().exp()  # 每个 V 头学到的衰减速率 [num_v_heads]
        step = F.softplus(a.float() + self.dt_bias)  # 当前 token 的衰减步长 [b, s, num_v_heads]
        g = -rate * step  # shape [t, num_v_heads]
        g = g.exp()

        # q, k, v shape [t, num_v_heads, 1, head_dim] 复制 N 份直接对应了 v 头，一次性直接补完 unsqueeze 为了下面方便计算 @ 时候更方便
        how_many_v_heads_are_assigned_to_one_qk_head = self.num_v_heads // self.num_qk_heads
        q = q.repeat_interleave(how_many_v_heads_are_assigned_to_one_qk_head, dim=1).unsqueeze(-2)
        k = k.repeat_interleave(how_many_v_heads_are_assigned_to_one_qk_head, dim=1).unsqueeze(-2)
        v = v.unsqueeze(-2)

        # 不同 batch 的相同位置的向量并行运算
        with record_function("state calc multi batch"):
            q_batched = pad_sequence(
                q.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=0,
            )
            k_batched = pad_sequence(
                k.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=0,
            )
            v_batched = pad_sequence(
                v.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=0,
            )
            # batched qkv shape [batch_size, max_seq_len, num_v_heads, 1, head_dim]
            decay_batched = pad_sequence(
                g.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=1,
            )
            beta_batched = pad_sequence(
                b.split(every_batch_length_list, dim=0),
                batch_first=True,
                padding_value=0,
            )
            # decay beta shape [batch_size, max_seq_len, num_v_heads]

            last_recurrent_state = self.recurrent_state_cache[delta_net_cache_slot_ids]
            # state shape [batch_size, num_v_heads, k_head_dim, v_head_dim]

            core_attn_out = torch.zeros(
                len(every_batch_length_list),
                max(every_batch_length_list),
                self.num_v_heads,
                self.head_dim,
                device=hidden_states.device,
                dtype=torch.float32,
            )
            for token_idx in range(max(every_batch_length_list)):
                with record_function(f"token_idx round {token_idx}"):
                    # qkv [batch_size, num_v_heads, 1, x_head_dim]
                    q_vec = q_batched[:, token_idx]
                    k_vec = k_batched[:, token_idx]
                    v_vec = v_batched[:, token_idx]

                    # decay beta [batch_size, num_v_heads]
                    decay = decay_batched[:, token_idx]
                    beta = beta_batched[:, token_idx]

                    last_recurrent_state = last_recurrent_state * decay.reshape(decay.size(0), -1, 1, 1)  # 自动广播
                    kv_mem = k_vec @ last_recurrent_state
                    delta = (v_vec - kv_mem) * beta.reshape(beta.size(0), -1, 1, 1)
                    last_recurrent_state += k_vec.transpose(-1, -2) @ delta
                    core_attn_out[:, token_idx] = (q_vec @ last_recurrent_state).squeeze(2)
                    ckpt_slot = state_ckpt_slots[:, token_idx]  # shape [batch_size]
                    mask = ckpt_slot >= 0
                    self.recurrent_state_cache[ckpt_slot[mask]] = last_recurrent_state[mask]
            self.recurrent_state_cache[delta_net_cache_slot_ids] = last_recurrent_state
            temp = [core_attn_out[batch, :seq_len] for batch, seq_len in enumerate(every_batch_length_list)]
            core_attn_out = torch.cat(temp, dim=0)



        z = self.in_proj_z(hidden_states).reshape(-1, self.head_dim)
        core_attn_out = core_attn_out.reshape(-1, self.head_dim)
        core_attn_out = self.norm(core_attn_out, z).reshape(t_len, -1)

        output = self.out_proj(core_attn_out.to(hidden_states.dtype))
        return output


    def forward(
            self,
            hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        with record_function("gdn layer forward"):
            return self.forward_mixed_261229(hidden_states)




# Attention

class Qwen35RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Qwen3_5 is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # input q, k shape [t, heads, head_dim]
    cos = cos.unsqueeze(unsqueeze_dim)  # shape [t, 1, 64]
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1] # 64
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class Qwen35Attention(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            head_dim: int,
            num_q_heads: int,
            num_kv_heads: int,
            attention_dropout: float,
            attention_bias: bool,
            rms_norm_eps: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.rms_norm_eps = rms_norm_eps

        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_q_heads * self.head_dim * 2, bias=self.attention_bias
        )   # q and gate is all in here.
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_q_heads * self.head_dim, self.hidden_size, bias=self.attention_bias
        )
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=self.rms_norm_eps)  # unlike olmo, qwen does norm only on the head dim!
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=self.rms_norm_eps)  # thus post q_norm does not need reshape


        self.attn = Attention(
            self.num_q_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )


    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1] # hidden_states.shape: list[t, h]
        hidden_shape = (*input_shape, -1, self.head_dim) # [t, num_xx_heads, head_dim]

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            chunks=2,
            dim=-1
        )
        gate = gate.reshape(*input_shape, -1)   # [t, num_q_heads * head_dim]

        query_states = self.q_norm(query_states.view(hidden_shape)) # [t, num_q_heads, head_dim]
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)) # [t, num_kv_heads, head_dim]
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        value_states = self.v_proj(hidden_states).view(hidden_shape)  # [t, num_kv_heads, head_dim]

        attn_output = self.attn(query_states, key_states, value_states)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output


# FFN


class Qwen35FFN(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj





class Qwen35DecoderBlock(nn.Module):
    def __init__(
            self,
            config: Qwen3_5TextConfig,
            layer_idx: int,
    ):
        super().__init__()
        self.config = config
        self.block_type = self.config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_qk_heads=config.linear_num_key_heads,
                num_v_heads=config.linear_num_value_heads,
                head_dim=config.linear_key_head_dim,
            )
        else:
            self.self_attn = Qwen35Attention(
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                attention_dropout=config.attention_dropout,
                attention_bias=config.attention_bias,
                rms_norm_eps=config.rms_norm_eps,
            )

        self.mlp = Qwen35FFN(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
        )
        self.input_layernorm = Qwen35RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = Qwen35RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
            )
        else:
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
            )

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states



# Rotate Embeddings, copied from HG/transformers/models/qwen3_5/modeling_qwen3_5.py

class Qwen3_5TextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(
        config: Qwen3_5TextConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @dynamic_rope_update
    def forward(self, x, position_ids): # modified, only support text, no more MRoPE
        # in nanovllm, packed sequences, so position_ids.shape is [T]: [0, 1, 2, 3, ...., T-1]
        # position_ids[..., None] adds a new dim: [[0], [1], [2], ...., [T-1]], packed seq also can support.
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)  # [T, 1] * [32] -> [T, 32], token position t has 32 angle for 32 pair vec to rotate.
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        sin = torch.cat((sin, sin), dim=-1)
        cos = torch.cat((cos, cos), dim=-1)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)



# Model

class Qwen35TextModel(nn.Module):
    def __init__(
            self,
            config: Qwen3_5TextConfig,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen35DecoderBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
        self.config = config

    def forward_clean(  # no profiler version forward()
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.embed_tokens(input_ids)

        # pure text model position_id shape: [b, s]
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) # shape [seq_len]
            position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[0], -1) # [b, s]


        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.norm(hidden_states)

        return hidden_states


    def forward_profiler(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.embed_tokens(input_ids)

        # pure text model position_id shape: [b, s]
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) # shape [seq_len]
            position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[0], -1) # [b, s]

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)


        context = get_context()
        if context.is_warmup:
            for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                hidden_states = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                )
        else:
            for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                if i == 0:  # delta net layer
                    with profiler.profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                                f"/home/sail/projects/nano-vllm/logs/{dbg.now_str}/"),
                    ) as prof:
                        hidden_states = decoder_layer(
                            hidden_states,
                            position_embeddings=position_embeddings,
                        )
                else:
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                    )


        hidden_states = self.norm(hidden_states)
        return hidden_states


    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        import dbg
        if dbg.ENABLE_PROFILER:
            return self.forward_profiler(input_ids, position_ids)
        else:
            return self.forward_clean(input_ids, position_ids)


class Qwen35ForCausalLM(nn.Module):

    def __init__(
        self,
        config: Qwen3_5TextConfig
    ) -> None:
        super().__init__()
        self.model = Qwen35TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, position_ids)

    @staticmethod
    def print_top_k(logits, k=10, model="Qwen/Qwen3.5-2B"):
        import dbg
        dbg.d(logits_shape=logits.shape)
        # noinspection PyNoneFunctionAssignment
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=model,
            local_files_only=True,
        )
        for seq_logits in logits:
            values, indices = seq_logits.topk(10, dim=-1)
            for value, idx in zip(values, indices):
                token = tokenizer.decode([idx.item()])
                dbg.d(idx=idx.item(), token=repr(token), p=value.item())


    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # example qwen3 用的是并行的 class，这里用最普通的 nn.Linear
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] -1
            hidden_states = hidden_states[last_indices]

        logits = self.lm_head(hidden_states)
        # self.print_top_k(logits)
        return logits

    def compute_logits_mixed(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        context = get_context()
        last_indices = context.cu_seqlens_q[1: ] -1
        hidden_states = hidden_states[last_indices]
        logits = self.lm_head(hidden_states)
        # self.print_top_k(logits)
        return logits



def verify_structure(repo_id="Qwen/Qwen3.5-9B"):
    import json
    from huggingface_hub import hf_hub_download

    config = AutoConfig.from_pretrained(repo_id)
    text_config = config.text_config

    index_path = hf_hub_download(
        repo_id=repo_id,
        filename="model.safetensors.index.json",
    )

    with open(index_path, "r") as f:
        weight_map = json.load(f)["weight_map"]
        for name in weight_map:
            print(name)

    with torch.device("meta"):
        model = Qwen35ForCausalLM(text_config)
        for name, param in model.named_parameters():
            print(name, param.shape, param.device)

        model_names = set(dict(model.named_parameters()))
        checkpoint_names = {
            name.replace("model.language_model.", "model.", 1)
            for name in weight_map
            if not name.startswith(("model.visual.", "mtp."))
        }
        print("Missing:", model_names - checkpoint_names)
        print("Unexpected:", checkpoint_names - model_names)



def download_weight(repo_id="Qwen/Qwen3.5-9B"):
    from huggingface_hub import snapshot_download
    model_path = snapshot_download(
        repo_id=repo_id,
        allow_patterns=["*.safetensors", "*.json"],
    )
    print(model_path)

if __name__ == "__main__":
    verify_structure(repo_id="Qwen/Qwen3.5-2B")
