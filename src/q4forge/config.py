"""Carga de configuración de Qwen4-35B-A3B y creación del Mini-Qwen4.

Todo se deriva de ``meta/config.json`` (el config real del modelo en el Hub):
nunca se adivinan nombres de campos. El Mini-Qwen4 reduce ÚNICAMENTE el número
de capas (4 = un bloque 3:1 completo con ``layers.1.ple``), el número de
expertos, el ``ngram_vocab_size_base`` y (opcionalmente) el vocabulario.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_DIR = PROJECT_ROOT / "meta"
CONFIG_PATH = META_DIR / "config.json"

# Vocabulario real de Qwen4-35B-A3B
REAL_VOCAB_SIZE = 248_320
REAL_EOS_TOKEN_ID = 248_044


def load_text_config_dict(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Devuelve el sub-dict ``text_config`` del config.json real (o el propio dict si no viene anidado)."""
    cfg = json.loads(Path(path).read_text())
    return cfg.get("text_config", cfg)


def load_vision_config_dict(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Devuelve el sub-dict ``vision_config`` del config.json real."""
    cfg = json.loads(Path(path).read_text())
    return cfg["vision_config"]


def make_vision_config(depth: int | None = None, **overrides: Any):
    """``Qwen4MoeVisionConfig`` desde el vision_config real de meta/config.json.

    ``depth`` permite el ViT mini (4 capas para tests de paridad/packing) o el
    real de 27 capas (~0,83 GiB BF16) para el test de estrés de 4,09 MP.
    """
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig

    kwargs = dict(load_vision_config_dict())
    if depth is not None:
        kwargs["depth"] = depth
    kwargs.update(overrides)
    return Qwen4MoeVisionConfig(**kwargs)


def make_mini_vlm_config(
    vocab_size: int | None = None,
    num_experts: int = 16,
    vision_depth: int = 4,
    ngram_vocab_size_base: int = 4096,
    num_hidden_layers: int = 4,
    **overrides: Any,
):
    """``Qwen4MoeConfig`` multimodal: Mini-Qwen4 de texto + ViT (mini o real).

    - text_config: mismo Mini-Qwen4 de Spec #1 (3 GDN + 1 QSA, ``layers.1.ple``).
    - vision_config: dimensiones reales (hidden 1152, 16 cabezas de 72, merger
      4608->2048) con ``depth`` configurable (4 para tests, 27 real).
    - Con ``vocab_size`` reducido, los ids de tokens especiales de visión se
      re-mapean dentro del vocab (``image_token_id`` debe ser un id válido para
      ``embed_tokens`` y para el hash n-grama del PLE).
    """
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    text_config = make_mini_text_config(
        vocab_size=vocab_size,
        num_experts=num_experts,
        ngram_vocab_size_base=ngram_vocab_size_base,
        num_hidden_layers=num_hidden_layers,
    )
    vision_config = make_vision_config(depth=vision_depth)
    cfg = Qwen4MoeConfig(text_config=text_config, vision_config=vision_config)

    if vocab_size is not None and vocab_size != REAL_VOCAB_SIZE:
        # Tokens especiales de visión dentro del vocab reducido. El EOS ya está
        # en vocab_size-1; usamos los siguientes ids libres por debajo.
        cfg.image_token_id = vocab_size - 2
        cfg.video_token_id = vocab_size - 3
        cfg.vision_start_token_id = vocab_size - 4
        cfg.vision_end_token_id = vocab_size - 5
    if overrides:
        for key, value in overrides.items():
            setattr(cfg, key, value)
    return cfg


def make_mini_text_config(
    vocab_size: int | None = None,
    num_experts: int = 16,
    ngram_vocab_size_base: int = 4096,
    num_hidden_layers: int = 4,
    **overrides: Any,
):
    """Construye un ``Qwen4MoeTextConfig`` para Mini-Qwen4.

    - ``num_hidden_layers=4`` con el MISMO patrón 3:1 del modelo real
      (3x GatedDeltaNet + 1x full-attention QSA) y ``ple_layer_ids=[2]``
      (el módulo PLE vive en ``layers.1.ple`` y alimenta a la capa 2).
    - Se mantienen las dimensiones reales: hidden 2048, GDN 16/32 cabezas de
      128, QSA 16 cabezas de 256 con RoPE parcial 0.25, MoE intermedio 512,
      4 streams de HyperConnections, PLE embed 2048, compresión QSA de 4.
    - Se reducen solo: ``num_experts``, ``ngram_vocab_size_base`` y (opcional)
      ``vocab_size``. Si ``vocab_size`` difiere del real, el EOS se re-mapea a
      ``vocab_size - 1`` (el EOS solo se usa como relleno de contexto n-grama).
    """
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    real = load_text_config_dict()
    kwargs = dict(real)

    # --- reducciones del mini ---
    kwargs["num_hidden_layers"] = num_hidden_layers
    # Patrón 3:1 real truncado: los primeros `num_hidden_layers` del patrón completo.
    layer_types = real["layer_types"]
    kwargs["layer_types"] = layer_types[:num_hidden_layers]
    assert kwargs["layer_types"].count("full_attention") >= 1, "el mini necesita >= 1 capa full-attention"
    kwargs["num_experts"] = num_experts
    assert num_experts >= real["num_experts_per_tok"], "num_experts debe ser >= num_experts_per_tok (top-8)"
    kwargs["ngram_vocab_size_base"] = ngram_vocab_size_base
    if vocab_size is not None and vocab_size != real["vocab_size"]:
        kwargs["vocab_size"] = vocab_size
        kwargs["eos_token_id"] = vocab_size - 1
        if kwargs.get("bos_token_id") is not None:
            kwargs["bos_token_id"] = vocab_size - 1

    # MTP/vision no aplican al modelo de texto puro.
    kwargs.pop("mtp", None)

    kwargs.update(overrides)
    return Qwen4MoeTextConfig(**kwargs)
