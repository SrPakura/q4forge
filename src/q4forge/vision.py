"""Torre visual de Qwen4-35B-A3B: réplica fiel de ``Qwen4MoeVisionModel``.

Réplica exacta de ``meta/modeling_qwen4_moe.py`` (transformers 5.26.0) con dos
diferencias de EJECUCIÓN controladas (misma matemática):

1. Atención del ViT mediante ``F.scaled_dot_product_feature_attention`` —
   nunca eager O(N²) — aislada por imagen (una imagen jamás atiende a otra).
2. ``vision_mode``:
   - ``"frozen_vit_trainable_merger"`` (default): los bloques del ViT corren
     imagen a imagen dentro de ``torch.no_grad()`` (pico de VRAM mínimo aun con
     ~16k parches); el merger corre con gradientes activados.
   - ``"trainable_vit"``: bloques con gradientes + gradient checkpointing por
     bloque (preparado para LoRA en ViT en Spec #3).

El layout de ``pixel_values`` es el del procesador (orden block-major del
spatial merge 2x2): patch_embed produce parches raster que el procesador YA
permutó, y pos_embed interpolado + RoPE axial + merger asumen ese orden.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class VisionRotaryEmbedding(nn.Module):
    """RoPE axial 2D del ViT (mismas frecuencias para H y W; rotación completa)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_heads
        spatial_dim = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, x, position_ids):
        # position_ids: (N, 2) — columna 0 = coord h, columna 1 = coord w
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos, sin = freqs.cos(), freqs.sin()
        cos = self.recomposition_frequencies(cos.flatten(1))
        sin = self.recomposition_frequencies(sin.flatten(1))
        return cos, sin

    def recomposition_frequencies(self, freq):
        return torch.cat([freq, freq], dim=-1)


class VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        # hidden_act = "gelu_pytorch_tanh" -> GELU aproximada por tanh (ACT2FN)
        if config.hidden_act == "gelu_pytorch_tanh":
            self.act_fn = nn.GELU(approximate="tanh")
        elif config.hidden_act == "gelu_pytorch":
            self.act_fn = nn.GELU()
        else:
            from transformers.activations import ACT2FN

            self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class VisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        return self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)


class VisionPatchMerger(nn.Module):
    def __init__(self, config, use_postshuffle_norm: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()  # GELU exacta, como el oráculo (no tanh)
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class VisionAttention(nn.Module):
    """Atención del ViT con SDPA aislada por imagen (PROHIBIDO eager O(N²))."""

    def __init__(self, config) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5

    def forward(
        self,
        hidden_states: torch.Tensor,  # [N, hidden]
        cu_seqlens: torch.Tensor,  # segmentos (por frame/imagen)
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        # (N, H, D) -> (1, H, N, D)
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        q_splits, k_splits, v_splits = (
            torch.split(t, lengths, dim=2) for t in (query_states, key_states, value_states)
        )
        attn_outputs = [
            F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling)
            for q, k, v in zip(q_splits, k_splits, v_splits)
        ]
        attn_output = torch.cat(attn_outputs, dim=2)  # (1, H, N, D)

        # (1, H, N, D) -> (N, H*D): transponer ANTES del reshape (la interfaz
        # sdpa del oráculo devuelve el output ya transpuesto a token-major)
        attn_output = attn_output.transpose(1, 2).reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class VisionBlock(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(config=config)
        self.mlp = VisionMLP(config=config)
        self.gradient_checkpointing = False

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                self._forward, hidden_states, cu_seqlens, position_embeddings, use_reentrant=False
            )
        return self._forward(hidden_states, cu_seqlens, position_embeddings)

    def _forward(self, hidden_states, cu_seqlens, position_embeddings):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class VisionTower(nn.Module):
    """Réplica de ``Qwen4MoeVisionModel`` (nombres de parámetros idénticos)."""

    def __init__(self, config, vision_mode: str = "frozen_vit_trainable_merger"):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = VisionPatchEmbed(config=config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        self.rotary_emb = VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([VisionBlock(config) for _ in range(config.depth)])
        self.merger = VisionPatchMerger(config=config, use_postshuffle_norm=False)

        self._gradient_checkpointing = False
        assert vision_mode in ("frozen_vit_trainable_merger", "trainable_vit")
        self._vision_mode = vision_mode
        self._sync_block_checkpointing()

    def _sync_block_checkpointing(self) -> None:
        enable = self._gradient_checkpointing and self._vision_mode == "trainable_vit"
        for blk in self.blocks:
            blk.gradient_checkpointing = enable

    @property
    def gradient_checkpointing(self) -> bool:
        return self._gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = bool(enabled)
        self._sync_block_checkpointing()

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    @property
    def vision_mode(self) -> str:
        return self._vision_mode

    @vision_mode.setter
    def vision_mode(self, mode: str) -> None:
        assert mode in ("frozen_vit_trainable_merger", "trainable_vit")
        self._vision_mode = mode
        self._sync_block_checkpointing()

    def set_vision_mode(self, mode: str):
        self.vision_mode = mode

    def _run_blocks(self, hidden_states, cu_seqlens, position_embeddings):
        for blk in self.blocks:
            hidden_states = blk(hidden_states, cu_seqlens, position_embeddings)
        return hidden_states

    def _forward_image(
        self,
        pixel_values: torch.Tensor,  # [n_patches_i, C*T*P*P] de UNA imagen
        grid_thw: torch.Tensor,  # [1, 3]
    ) -> torch.Tensor:
        """Forward completo de UNA imagen (patch_embed -> blocks -> merger).

        Procesar imagen a imagen hace la torre DETERMINISTA respecto a la
        composición del pack: los kernels de conv/GEMM se eligen por la forma
        de la propia imagen, no del lote (diferencias de redondeo de cuDNN/cuBLAS
        ~1e-6 que el gate sqrt del PLE amplificaría). Todas las ops son por
        fila/imagen: la matemática es idéntica al procesado conjunto.
        """
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens = torch.tensor(
            [0, int(grid_thw[0, 0] * grid_thw[0, 1] * grid_thw[0, 2])],
            device=pixel_values.device,
            dtype=torch.int32,
        )

        hidden_states = self.patch_embed(pixel_values)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        if self.vision_mode == "trainable_vit":
            hidden_states = self._run_blocks(hidden_states, cu_seqlens, (cos, sin))
        elif torch.is_grad_enabled():
            # frozen_vit_trainable_merger con entrenamiento activo: los bloques
            # del ViT corren dentro de no_grad (pico de VRAM mínimo); solo el
            # merger queda en el grafo.
            with torch.no_grad():
                hidden_states = self._run_blocks(hidden_states, cu_seqlens, (cos, sin))
        else:
            hidden_states = self._run_blocks(hidden_states, cu_seqlens, (cos, sin))

        return self.merger(hidden_states)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """``pixel_values`` [N_patches, C*T*P*P] -> embeddings merged [N_tokens, out_hidden]."""
        counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
        outs = []
        start = 0
        for i, n in enumerate(counts):
            outs.append(self._forward_image(pixel_values[start : start + n], grid_thw[i : i + 1]))
            start += n
        return torch.cat(outs, dim=0)
