"""Qwen4TrainModel: réplica fiel de Qwen4MoeTextModel (texto puro) para entrenamiento.

Matemática replicada de ``meta/modeling_qwen4_moe.py`` (transformers 5.26.0,
soporte nativo qwen4_moe). Mejoras sobre el oráculo:

1. ``load_from_oracle``: copia exacta de pesos (nombres de parámetros idénticos).
2. Sequence Packing sin contaminación en los 4 puntos críticos:
   - Punto 1 (Engram/PLE n-grams): las fronteras de documento (y los EOS
     internos) reinician el contexto n-grama con relleno EOS, replicando
     ``_shift_right_ignore_eos`` del oráculo con su semántica ``seq_idx``.
   - Punto 2 (Conv1d causal): GDN usa ``causal_conv1d_fn`` con ``seq_idx``
     (aislamiento EXACTO verificado); el conv dilatado del PLE usa fallback
     PyTorch POR DOCUMENTO (el kernel CUDA no soporta dilation, como
     anticípó la spec: se enmascara por documento en vez de por batch).
   - Punto 3 (Gated DeltaNet): ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``
     con ``cu_seqlens`` reinicia el estado recurrente en cada frontera
     (aislamiento EXACTO verificado).
   - Punto 4 (QSA): compresión alineada POR DOCUMENTO (cada documento forma sus
     propios bloques de ``indexer_compress_ratio`` desde su inicio; los
     bloques incompletos nunca se mezclan entre documentos), selección top-k
     por documento y atención exacta (softmax fp32) con máscara de selección.
3. Loss fusionada: ``LigerFusedLinearCrossEntropyLoss`` (vocabulario completo
   sin materializar logits), o ``F.cross_entropy`` para referencia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import make_mini_text_config  # noqa: F401  (re-export útil)
from .fla_compat import patch_fla_for_sm80
from .packing import PackedBatch

patch_fla_for_sm80()

# ---------------------------------------------------------------------------
# Constantes hash del n-grama (idénticas al oráculo)
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


# ---------------------------------------------------------------------------
# Normas (idénticas al oráculo)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Qwen4MoeTextRMSNorm: norma en fp32, escala (1 + w), group RMS opcional."""

    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x):
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


class RMSNormGated(nn.Module):
    """Qwen4MoeTextRMSNormGated: norma -> peso -> puerta (silu por defecto)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        act = torch.sigmoid(gate.to(torch.float32)) if self.activation == "sigmoid" else F.silu(gate.to(torch.float32))
        hidden_states = hidden_states * act
        return hidden_states.to(input_dtype)


# ---------------------------------------------------------------------------
# Gated DeltaNet (capas linear_attention) — Punto 3 de aislamiento
# ---------------------------------------------------------------------------
class GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, bias=False,
            kernel_size=self.conv_kernel_size, groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps,
                                 activation=config.output_gate_type or config.hidden_act)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden_states: torch.Tensor, seq_idx: torch.Tensor | None, cu_seqlens: torch.Tensor | None):
        from causal_conv1d import causal_conv1d_fn
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # (B, C, T)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # --- Punto 2 de aislamiento: conv causal con seq_idx (layout channel-last)
        x_cl = mixed_qkv.transpose(1, 2).contiguous()  # (B, T, C) en memoria
        conv_out = causal_conv1d_fn(
            x_cl.transpose(1, 2),  # vista (B, C, T) con stride(1)==1
            self.conv1d.weight.reshape(self.conv_dim, self.conv_kernel_size),
            None,
            seq_idx=seq_idx.to(torch.int32) if seq_idx is not None else None,
            activation=self.activation,
        )
        mixed_qkv = conv_out.transpose(1, 2)  # (B, T, C)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        # --- Punto 3 de aislamiento: chunk_gated_delta_rule con cu_seqlens
        core_attn_out, _ = chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


# ---------------------------------------------------------------------------
# MoE (réplica exacta del oráculo; expertos apilados en tensores 3D)
# ---------------------------------------------------------------------------
class TopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class Experts(nn.Module):
    """Colección de expertos apilados como tensores 3D (como el checkpoint real)."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


class MLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = TopKRouter(config)
        self.experts = Experts(config)
        self.shared_expert = MLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        shared_expert_output = torch.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
        expert_output = expert_output + shared_expert_output
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)


# ---------------------------------------------------------------------------
# Engram / PLE — Punto 1 de aislamiento (n-gramas por documento)
# ---------------------------------------------------------------------------
class NGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim: int, layer_idx: int, ple_layer_index: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.layer_multipliers = nn.Buffer(
            _build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed)
        )
        self.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(self.head_vocab_sizes, dtype=torch.long))
        self.ngram_heads_offsets = nn.Buffer(torch.tensor(self.head_offsets, dtype=torch.long))
        ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
        self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)

    def _shift_ignore_crossing(self, token_ids: torch.Tensor, doc_starts: torch.Tensor, shift: int) -> torch.Tensor:
        """Réplica de ``_shift_right_ignore_eos`` con fronteras de documento.

        Una posición t toma el token de t-shift solo si:
          - t-shift >= 0, y
          - no hay NI un EOS NI una frontera de documento entre t-shift y t.
        En caso contrario se usa EOS (igual que el inicio de secuencia).
        """
        seq_len = token_ids.shape[1]
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long).unsqueeze(0)

        # Reinicio por EOS interno (semántica del oráculo)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [eos_positions.new_full((1, 1), -1), previous_eos_inclusive[:, :-1]], dim=1
        )
        segment_start_eos = previous_eos + 1

        # Reinicio por frontera de documento (semántica seq_idx del oráculo)
        segment_start = torch.maximum(segment_start_eos, doc_starts)
        position_in_segment = positions - segment_start

        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(self, input_ids: torch.Tensor, doc_starts: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.long()
        shifted_tokens = [
            self._shift_ignore_crossing(input_ids, doc_starts, shift) for shift in range(self.ngram_size)
        ]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * self.layer_multipliers[position])
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)
        return self.ngram_embedding(ngram_ids).flatten(-2)


class PLELayer(nn.Module):
    def __init__(self, config, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        self.conv_dilation = config.ngram_size
        self.ple_embed_dim = ple_embed_dim
        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden_size, hc_hidden_size,
            kernel_size=conv_kernel_size, groups=hc_hidden_size,
            dilation=self.conv_dilation, bias=False,
        )

    def _short_conv_per_doc(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
        """Conv1d causal dilatada POR DOCUMENTO (fallback PyTorch exacto).

        El kernel CUDA de causal-conv1d no soporta ``dilation``; replicamos la
        matemática del fallback del oráculo (F.conv1d con padding (k-1)*d) pero
        por documento, de modo que ninguna frontera cruce contextos.
        """
        x = hidden_states.transpose(1, 2)  # (B, C, T)
        weight = self.conv1d.weight  # (C, 1, K)
        padding = (weight.shape[-1] - 1) * self.conv_dilation

        if cu_seqlens is None or cu_seqlens.numel() <= 2:
            out = F.conv1d(x, weight, padding=padding, groups=x.shape[1], dilation=self.conv_dilation)[:, :, : x.shape[-1]]
            return F.silu(out).transpose(1, 2)

        outs = []
        for i in range(cu_seqlens.numel() - 1):
            s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
            out_d = F.conv1d(x[:, :, s:e], weight, padding=padding, groups=x.shape[1], dilation=self.conv_dilation)
            outs.append(F.silu(out_d[:, :, : e - s]))
        return torch.cat(outs, dim=-1).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        doc_starts: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        embeddings = self.ple_embedding(input_ids, doc_starts)
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        output = gated_value + self._short_conv_per_doc(gated_value_normed, cu_seqlens)
        return output


# ---------------------------------------------------------------------------
# QSA (indexador + atención exacta) — Punto 4 de aislamiento
# ---------------------------------------------------------------------------
def select_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def prepare_compression_groups(states: torch.Tensor, group_size: int):
    """Agrupa en bloques de ``group_size`` alineados al INICIO del documento.

    La compresión QSA se calcula POR DOCUMENTO: los bloques de 4 nunca mezclan
    tokens de documentos distintos y el bloque incompleto final queda como
    tail (fuera del presupuesto de selección). Esto resuelve el requisito de
    la spec: doc_B siempre empieza en su propio bloque limpio.
    """
    batch_size, seq_length, dim = states.shape
    num_candidates = (seq_length + group_size - 1) // group_size

    window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    slots = torch.arange(seq_length, device=states.device)
    window.scatter_add_(1, slots[None, :, None].expand(batch_size, seq_length, dim), states)

    groups = window.unflatten(1, (-1, group_size))
    tail = groups[0, seq_length // group_size]  # último bloque (posiblemente incompleto), como el oráculo
    return groups[:, :-1], tail


def select_compression_indices(scores: torch.Tensor, budget: int, group_size: int) -> torch.Tensor:
    """Selección causal de bloques completos + tail, por documento.

    Réplicas exactas de ``select_compression_indices`` del oráculo para una
    secuencia sin padding (counts = 0..L): solo los bloques COMPLETOS anteriores
    al token son candidatos; el bloque incompleto final se añade como tail
    fuera del presupuesto; -1 para selecciones no disponibles.
    """
    seq_length = scores.shape[-2]
    device = scores.device
    counts = torch.arange(seq_length + 1, device=device, dtype=torch.long)  # [0, 1, ..., L]
    counts = counts[None, :, None]
    increments = counts.diff(dim=1)  # todos 1 (sin padding)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)  # 1..L

    complete_groups = query_counts // group_size
    candidates = torch.arange(scores.shape[-1], device=device)
    invalid = candidates >= complete_groups
    scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    groups = select_topk_indices(scores, group_budget)

    offsets = torch.arange(group_size, device=device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    tail = complete_groups * group_size + offsets[:-1]
    indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)

    # Ranks -> índices físicos (sin padding: rank r -> posición r).
    # Se conservan los -1: build_selection_mask los descarta.
    return indices


class QSAIndexer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(
            config.hidden_size, (self.index_n_heads + config.indexer_kv_heads) * self.index_head_dim, bias=False
        )
        self.q_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

    def _compute_scores(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        group_size = self.compress_ratio

        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(batch_size, seq_length, self.index_n_heads, self.index_head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)

        rope_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)

        groups, _tail = prepare_compression_groups(states, group_size=group_size)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

        k = self.k_layernorm(keys.float().mean(dim=2).to(hidden_states.dtype))
        k = apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
        return scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

    def forward_doc(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Indexador sobre UN documento (sin padding): réplicas exactas del oráculo."""
        scores = self._compute_scores(hidden_states, cos, sin)
        return select_compression_indices(scores, self.token_budget, group_size=self.compress_ratio)

    def forward_doc_blocks(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Índices de bloques de compresión seleccionados ``[1, T_d, group_budget]``."""
        scores = self._compute_scores(hidden_states, cos, sin)
        seq_length = scores.shape[-2]
        device = scores.device
        group_size = self.compress_ratio
        query_counts = torch.arange(1, seq_length + 1, device=device, dtype=torch.long)[None, :, None]
        complete_groups = query_counts // group_size
        candidates = torch.arange(scores.shape[-1], device=device)
        scores = scores.masked_fill(candidates >= complete_groups, float("-inf"))
        return select_topk_indices(scores, self.token_budget // group_size)


class QSAttention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = QSAIndexer(config, layer_idx)

    def _attend_doc(self, query, key, value, selected_mask):
        """Atención exacta (softmax fp32) con máscara de selección aditiva."""
        key_states = repeat_kv(key, self.num_key_value_groups)
        value_states = repeat_kv(value, self.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * self.scaling
        attn_weights = attn_weights + selected_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        qsa_backend: str = "eager",
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(*input_shape, -1, self.head_dim)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(*input_shape, -1, self.head_dim)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*input_shape, -1, self.head_dim).transpose(1, 2)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        num_docs = 1 if cu_seqlens is None else int(cu_seqlens.numel() - 1)
        group_size = self.indexer.compress_ratio
        top_k_blocks = max(1, self.indexer.token_budget // group_size)
        dense_threshold = top_k_blocks * group_size

        if qsa_backend == "flex":
            from .flex_qsa import flex_qsa_attention

            if cu_seqlens is None:
                cu = torch.tensor([0, hidden_states.shape[1]], device=hidden_states.device, dtype=torch.int32)
            else:
                cu = cu_seqlens.to(torch.int32)
            cu_list = cu.tolist()
            selected_blocks_per_doc: list[torch.Tensor | None] = []
            for d in range(num_docs):
                s, e = int(cu_list[d]), int(cu_list[d + 1])
                if e - s <= dense_threshold:
                    selected_blocks_per_doc.append(None)
                else:
                    selected_blocks_per_doc.append(
                        self.indexer.forward_doc_blocks(hidden_states[:, s:e], cos[:, s:e], sin[:, s:e])
                    )
            attn_out = flex_qsa_attention(
                query_states,
                key_states,
                value_states,
                [],
                cu,
                top_k_blocks=top_k_blocks,
                compress_ratio=group_size,
                selected_blocks_per_doc=selected_blocks_per_doc,
            ).transpose(1, 2).reshape(1, hidden_states.shape[1], -1)
        else:
            topk_per_doc = []
            slices = []
            for d in range(num_docs):
                if cu_seqlens is None:
                    s, e = 0, hidden_states.shape[1]
                else:
                    s, e = int(cu_seqlens[d]), int(cu_seqlens[d + 1])
                # --- Punto 4: indexador, compresión y selección POR DOCUMENTO
                topk_per_doc.append(self.indexer.forward_doc(hidden_states[:, s:e], cos[:, s:e], sin[:, s:e]))
                slices.append((s, e))

            min_dtype = torch.finfo(query_states.dtype).min
            attn_out = torch.empty(
                *input_shape, self.num_attention_heads * self.head_dim,
                device=hidden_states.device, dtype=hidden_states.dtype,
            )
            for (s, e), topk_indices in zip(slices, topk_per_doc):
                kv_length = e - s
                sel = build_selection_mask(topk_indices, kv_length)  # (B, L, kv) bool
                sel_mask = torch.where(
                    sel, torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
                    torch.full((), min_dtype, device=hidden_states.device, dtype=hidden_states.dtype),
                ).unsqueeze(1)  # (B, 1, L, kv)
                out_d = self._attend_doc(
                    query_states[:, :, s:e], key_states[:, :, s:e], value_states[:, :, s:e], sel_mask
                )
                attn_out[:, s:e] = out_d.reshape(1, e - s, -1)

        attn_output = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_output)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def build_selection_mask(topk_indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """Máscara booleana de posiciones seleccionadas (-1 = inválido), como el oráculo."""
    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    safe_indices = topk_indices.clamp(0, kv_length - 1)
    selected_counts = torch.zeros(*topk_indices.shape[:-1], kv_length, dtype=torch.int32, device=topk_indices.device)
    if kv_length > 0:
        selected_counts.scatter_add_(-1, safe_indices.long(), topk_valid.int())
    return selected_counts.ne(0)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
    q_rotated = torch.cat([q_rope, q_nope], dim=-1)

    if k is not None:
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos) + (rotate_half(k_rope) * sin)
        k_rotated = torch.cat([k_rope, k_nope], dim=-1)
        return q_rotated, k_rotated
    return q_rotated


class TextRotaryEmbedding(nn.Module):
    """RoPE parcial (0.25) con recomposición MRoPE 3D exacta del oráculo.

    Acepta ``position_ids`` de texto puro ``[B, T]`` (las 3 rejillas MRoPE son
    idénticas: paridad bit-exacta con Spec #1) o MRoPE ``[3, B, T]`` con
    imágenes. La recomposición replica ``Qwen4MoeTextRotaryEmbedding``:
    base = fila T; los índices {1,4,...} toman la fila H y {2,5,...} la fila W
    según ``mrope_section`` (11+11+10 = 32 freqs para dim 64); luego
    ``cat(f, f)``.
    """

    def __init__(self, config):
        super().__init__()
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = config.head_dim
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])
        self.register_buffer("_dummy", torch.zeros(0), persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.dim() == 2:  # [B, T]: texto puro -> 3 filas idénticas
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        # position_ids: [3, B, T]
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float)
        cos = self.recomposition_frequencies(freqs.cos())
        sin = self.recomposition_frequencies(freqs.sin())
        return cos.to(dtype), sin.to(dtype)

    def recomposition_frequencies(self, freq: torch.Tensor) -> torch.Tensor:
        """freq: [3, B, T, F] -> [B, T, 2F] (réplica exacta del oráculo)."""
        freqs_thw = freq[0]
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


# ---------------------------------------------------------------------------
# HyperConnections (GatedResidual del oráculo)
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    def __init__(self, config, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
        input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights


# ---------------------------------------------------------------------------
# DecoderLayer
# ---------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = QSAttention(config, layer_idx)
        self.mlp = SparseMoeBlock(config)
        ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None
        self.ple = PLELayer(config, layer_idx, ple_layer_index) if ple_layer_index is not None else None
        self.attn_hyper_connection = GatedResidual(config)
        self.mlp_hyper_connection = GatedResidual(config)

    def _forward_attn(self, hidden_states, cos, sin, ple_input_ids, doc_starts, seq_idx, cu_seqlens, qsa_backend="eager"):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, doc_starts, cu_seqlens)

        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, seq_idx=seq_idx, cu_seqlens=cu_seqlens)
        else:
            hidden_states = self.self_attn(hidden_states, cos, sin, cu_seqlens, qsa_backend=qsa_backend)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return hyper_input + injection.flatten(-2)

    def _forward_mlp(self, hidden_states):
        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return hyper_input + injection.flatten(-2)

    def forward(
        self,
        hidden_states,
        cos,
        sin,
        ple_input_ids,
        doc_starts,
        seq_idx,
        cu_seqlens,
        qsa_backend="eager",
        ckpt_mlp_only: bool = False,
    ):
        hidden_states = self._forward_attn(
            hidden_states, cos, sin, ple_input_ids, doc_starts, seq_idx, cu_seqlens, qsa_backend=qsa_backend
        )
        if ckpt_mlp_only and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._forward_mlp, hidden_states, use_reentrant=False)
        return self._forward_mlp(hidden_states)


# ---------------------------------------------------------------------------
# Modelo completo
# ---------------------------------------------------------------------------
@dataclass
class TrainOutput:
    loss: torch.Tensor
    logits: torch.Tensor | None = None
    num_valid_tokens: int = 0


class Qwen4TrainModel(nn.Module):
    """Modelo de entrenamiento (texto o VLM) con packing exacto + Liger CE.

    - Config de texto puro (Spec #1): ``Qwen4MoeTextConfig`` -> sin torre visual.
    - Config multimodal (Spec #2): ``Qwen4MoeConfig`` con ``text_config`` y
      ``vision_config`` -> añade ``self.visual`` (torre ViT + merger con nombres
      de parámetros idénticos al oráculo) y soporta MRoPE 3D e inyección de
      embeddings visuales en los placeholders ``image_token_id``.
    """

    def __init__(self, config, vision_mode: str = "frozen_vit_trainable_merger"):
        super().__init__()
        if getattr(config, "vision_config", None) is not None and getattr(config, "text_config", None) is not None:
            # Qwen4MoeConfig multimodal (VLM)
            self.config = config.text_config
            self.vision_config = config.vision_config
            self.image_token_id = config.image_token_id
            from .vision import VisionTower

            self.visual = VisionTower(config.vision_config, vision_mode=vision_mode)
        else:
            self.config = config
            self.vision_config = None
            self.image_token_id = None
            self.visual = None
        cfg = self.config
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg, layer_idx) for layer_idx in range(cfg.num_hidden_layers)]
        )
        self.rotary_emb = TextRotaryEmbedding(cfg)
        self.hyper_connection_mixer = GatedResidual(cfg, use_combine=False)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._flce = {}
        # Backend de la atención QSA: "flex" (flex_attention + BlockMask) por
        # defecto; "eager" disponible para diagnósticos y tests de paridad.
        self.qsa_backend = "flex"
        self._gradient_checkpointing = False
        self._ckpt_mode = "full"

    @property
    def gradient_checkpointing(self) -> bool:
        return self._gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = bool(enabled)
        if getattr(self, "visual", None) is not None:
            self.visual.gradient_checkpointing = self._gradient_checkpointing

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    @property
    def ckpt_mode(self) -> str:
        return self._ckpt_mode

    @ckpt_mode.setter
    def ckpt_mode(self, mode: str) -> None:
        assert mode in ("full", "selective", "off"), f"ckpt_mode inválido: {mode}"
        self._ckpt_mode = mode
        if mode == "off":
            self.gradient_checkpointing = False
        elif not self._gradient_checkpointing:
            self.gradient_checkpointing = True

    # -- carga exacta de pesos desde el oráculo -----------------------------
    def load_from_oracle(self, oracle_text_model: nn.Module, lm_head_weight: torch.Tensor):
        """Copia los pesos de un ``Qwen4MoeTextModel`` (+ lm_head) del oráculo.

        Los nombres de parámetros/buffers son idénticos, así que el state_dict
        es directamente compatible.
        """
        oracle_sd = oracle_text_model.state_dict()
        missing, unexpected = self.load_state_dict(oracle_sd, strict=False)
        ok = set(missing) == {"lm_head.weight"} and not unexpected
        if not ok:
            raise RuntimeError(f"load_from_oracle: tensores no esperados/ausentes: missing={missing}, unexpected={unexpected}")
        with torch.no_grad():
            self.lm_head.weight.copy_(lm_head_weight)

    def load_from_vlm_oracle(self, oracle_vlm: nn.Module):
        """Carga pesos completos (visual + text + lm_head) de un
        ``Qwen4MoeForConditionalGeneration`` oficial.

        ``model.language_model.X`` -> ``X``; ``model.visual.X`` -> ``visual.X``;
        ``lm_head.weight`` -> ``lm_head.weight``.
        """
        assert self.visual is not None, "load_from_vlm_oracle requiere un modelo VLM"
        remapped = {}
        for key, value in oracle_vlm.state_dict().items():
            if key.startswith("model.language_model."):
                remapped[key[len("model.language_model."):]] = value
            elif key.startswith("model.visual."):
                remapped["visual." + key[len("model.visual."):]] = value
            elif key == "lm_head.weight":
                remapped[key] = value
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"load_from_vlm_oracle: missing={missing}, unexpected={unexpected}"
            )

    # -- inicialización como el oráculo --------------------------------------
    def reset_parameters(self):
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        for module in self.modules():
            if isinstance(module, RMSNorm):
                nn.init.zeros_(module.weight)
            elif isinstance(module, RMSNormGated):
                nn.init.ones_(module.weight)
            elif isinstance(module, GatedDeltaNet):
                nn.init.ones_(module.dt_bias)
                with torch.no_grad():
                    module.A_log.copy_(torch.empty(module.num_v_heads).uniform_(0.01, 16).log_())
            elif isinstance(module, Experts):
                nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
                nn.init.normal_(module.down_proj, mean=0.0, std=std)
            elif isinstance(module, TopKRouter):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, PLELayer):
                nn.init.zeros_(module.conv1d.weight)

    # -- forward -------------------------------------------------------------
    def forward(
        self,
        batch: PackedBatch,
        use_liger: bool = True,
        return_logits: bool = False,
        loss_reduction: str = "mean",
        qsa_backend: str | None = None,
    ) -> TrainOutput:
        input_ids = batch.input_ids
        labels = batch.labels
        position_ids = batch.position_ids
        seq_idx = batch.seq_idx
        cu_seqlens = batch.cu_seqlens

        # Inicio de documento por posición (para los n-gramas del PLE)
        device = input_ids.device
        T = input_ids.shape[1]
        doc_starts = torch.zeros(1, T, dtype=torch.long, device=device)
        if cu_seqlens is not None and cu_seqlens.numel() > 2:
            boundaries = cu_seqlens[1:-1].long().to(device)
            # doc_starts[t] = posición de inicio del documento al que pertenece t
            seg = torch.searchsorted(boundaries, torch.arange(T, device=device), right=True)
            starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), boundaries])
            doc_starts = starts[seg].unsqueeze(0)

        hidden_states = self.embed_tokens(input_ids)

        # --- Engram CPU INT8 (Spec #3): prefetch asíncrono antes de la capa 0.
        # El tensor se consume al entrar en layers.1.ple (EngramBackedEmbedding).
        prefetcher = getattr(self, "engram_prefetcher", None)
        if prefetcher is not None:
            prefetcher.stage_and_launch(input_ids, cu_seqlens)

        # --- Inyección multimodal: embeddings visuales en los placeholders
        if self.visual is not None and batch.pixel_values is not None:
            image_embeds = self.visual(batch.pixel_values, batch.image_grid_thw)
            image_mask = (input_ids == self.image_token_id).unsqueeze(-1)
            n_image_tokens = int(image_mask.sum())
            assert n_image_tokens * hidden_states.shape[-1] == image_embeds.numel(), (
                f"tokens de imagen ({n_image_tokens}) != features visuales ({image_embeds.shape[0]})"
            )
            hidden_states = hidden_states.masked_scatter(image_mask, image_embeds.to(hidden_states.dtype))

        cos, sin = self.rotary_emb(position_ids, dtype=hidden_states.dtype)
        hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)

        backend = qsa_backend or self.qsa_backend
        use_ckpt = self._gradient_checkpointing and self._ckpt_mode != "off" and torch.is_grad_enabled()
        ckpt_mode = self._ckpt_mode
        for decoder_layer in self.layers:
            if use_ckpt:
                if ckpt_mode == "selective" and (
                    decoder_layer.layer_type == "full_attention"
                    or (decoder_layer.layer_idx % 3 == 0 and decoder_layer.ple is None)
                ):
                    # No recomputa QSA ni 1/3 de las GDN: solo checkpointa el bloque MoE.
                    hidden_states = decoder_layer(
                        hidden_states, cos, sin, input_ids, doc_starts, seq_idx, cu_seqlens, backend,
                        ckpt_mlp_only=True,
                    )
                else:
                    hidden_states = torch.utils.checkpoint.checkpoint(
                        decoder_layer, hidden_states, cos, sin, input_ids, doc_starts, seq_idx, cu_seqlens, backend,
                        use_reentrant=False,
                    )
            else:
                hidden_states = decoder_layer(
                    hidden_states, cos, sin, input_ids, doc_starts, seq_idx, cu_seqlens, backend
                )

        hidden_states = self.hyper_connection_mixer(hidden_states)

        if return_logits:
            logits = self.lm_head(hidden_states)
        else:
            logits = None

        if labels is None:
            return TrainOutput(loss=torch.zeros((), device=device), logits=logits, num_valid_tokens=0)

        # --- Parte 2: filtrado del lm_head sobre tokens válidos -------------
        # Los labels de PackedBatch llevan el shift YA aplicado (labels[t] =
        # input_ids[t+1] del MISMO doc, -100 en fronteras): los pares válidos
        # (hidden[t], labels[t]) son EXACTAMENTE los pares (hidden[t],
        # shift_labels[t+1]) del oráculo con labels crudos y -100 en el primer
        # token de cada documento. Filtramos ANTES de entrar a lm_head.
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_labels = labels.reshape(-1)
        valid_mask = flat_labels != -100
        num_valid_tokens = int(valid_mask.sum().item())

        if num_valid_tokens == 0:
            loss = flat_hidden.sum() * 0.0
            return TrainOutput(loss=loss, logits=logits, num_valid_tokens=0)

        valid_hidden = flat_hidden[valid_mask]
        valid_labels = flat_labels[valid_mask]

        if use_liger:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            if loss_reduction not in self._flce:
                self._flce[loss_reduction] = LigerFusedLinearCrossEntropyLoss(
                    ignore_index=-100, reduction=loss_reduction
                )
            loss = self._flce[loss_reduction](
                lin_weight=self.lm_head.weight, _input=valid_hidden, target=valid_labels
            )
        else:
            logits_f = logits if logits is not None else self.lm_head(hidden_states)
            loss = F.cross_entropy(
                logits_f.reshape(-1, logits_f.shape[-1]).float()[valid_mask], valid_labels
            )
            if loss_reduction == "sum":
                loss = loss * num_valid_tokens
        return TrainOutput(loss=loss, logits=logits, num_valid_tokens=num_valid_tokens)
