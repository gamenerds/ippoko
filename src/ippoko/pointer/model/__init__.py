# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_server/mlx_runner.py
"""Dexter-1 on MLX with no torch: a fire is prepared in numpy, encoded by the vendored MLX backbone, and read by numpy heads."""

from __future__ import annotations

import functools
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer

from ippoko.pointer.model.checkpoint import TOKENIZER, WEIGHTS, Checkpoint, download_model_dir, read_checkpoint
from ippoko.pointer.model.dexter_mlx.backbone import MlxBackbone, load_backbone_weights
from ippoko.pointer.model.heads import Heads, load_heads, read_heads
from ippoko.pointer.model.prepare import prepare
from ippoko.pointer.types import Fire, FireResult, PointerModel

__all__ = ["download_model_dir", "load_pointer_model"]

DTYPE = mx.bfloat16
QUANTIZE_GROUP = 64
TIMESTAMPS_CACHED = 4096


class DexterPointer:
    def __init__(self, checkpoint: Checkpoint, tokenizer: Tokenizer, backbone: MlxBackbone, heads: Heads):
        self.checkpoint = checkpoint
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.heads = heads
        self.encode_timestamp = functools.lru_cache(maxsize=TIMESTAMPS_CACHED)(self._encode_timestamp)

    def fire(self, fire: Fire) -> FireResult:
        prepared = prepare(self.checkpoint, self.encode_prompt, self.encode_timestamp, fire)
        hidden = self.backbone.encode_prefix(prepared.inputs).hidden[0]
        return read_heads(self.heads, self.checkpoint, prepared, hidden)

    def encode_prompt(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def _encode_timestamp(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            raise ValueError(f"tokenizer produced no ids for timestamp {text!r}")
        return ids


def load_pointer_model(model_dir: Path, *, bits: int | None = None) -> PointerModel:
    """`bits` quantizes the backbone's Linear layers after the bf16 weights load; norms and gates upstream keeps in fp32 stay so."""
    checkpoint = read_checkpoint(model_dir)
    backbone = MlxBackbone(checkpoint.text, checkpoint.vision, len(checkpoint.state_mean), checkpoint.head_tokens)
    load_backbone_weights(backbone, model_dir / WEIGHTS, DTYPE)
    if bits is not None:
        nn.quantize(backbone, group_size=QUANTIZE_GROUP, bits=bits, class_predicate=_quantizable)
        mx.eval(backbone.parameters())
    tokenizer = Tokenizer.from_file(str(model_dir / TOKENIZER))
    return DexterPointer(checkpoint, tokenizer, backbone, load_heads(model_dir / WEIGHTS))


def _quantizable(_path: str, module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) and module.weight.shape[-1] % QUANTIZE_GROUP == 0
