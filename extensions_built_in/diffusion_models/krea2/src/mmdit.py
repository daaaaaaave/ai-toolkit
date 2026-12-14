"""Krea 2 (K2) single-stream MMDiT backbone.

Vendored from the reference ``mmdit.py`` for ai-toolkit. This is a single-stream
MMDiT: Qwen3-VL text features are fused by a small ``TextFusionTransformer`` and
then concatenated with the patchified image latent tokens into one sequence that
flows through ``SingleStreamBlock`` layers. The model predicts the flow-matching
velocity on the image tokens.

Differences from the reference (all training-driven, numerically equivalent):
  - ``torch.compile`` decorators are dropped (they fight gradient checkpointing,
    LoRA module swapping and variable shapes during training).
  - Attention uses a plain ``F.scaled_dot_product_attention`` instead of forcing
    the cuDNN SDPA backend, so it works across dtypes / masks / backward.
  - ``enable_gradient_checkpointing`` / ``disable_gradient_checkpointing`` and a
    per-block ``torch.utils.checkpoint`` wrapper are added (gated on
    ``torch.is_grad_enabled()`` so eval/sampling never pays for it).
"""

from collections import OrderedDict
from dataclasses import dataclass
import math

import torch

from toolkit.models.v2._mixin import OstrisModelMixin
from toolkit.network_mixins import (
    extract_mps_fast_lora_chain_specs,
    extract_mps_fast_lora_spec,
)
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .metal_gqa import (
    _CKPT_MODE_RANK,
    flash_gqa_blhd,
    fused_gated_residual_bf16,
    fused_packed_qkvg_attn_bf16,
    fused_packed_qkvg_attn_wo_bf16,
    fused_packed_qkvg_attn_wo_i8,
    fused_packed_swiglu_gu_bf16,
    fused_packed_swiglu_gu_down_bf16,
    fused_packed_swiglu_gu_down_i8,
    fused_rmsnorm_bf16,
    fused_rmsnorm_mod_bf16,
    fused_rope_blhd,
    fused_swiglu_bf16,
    is_mps_block_checkpointed,
    maybe_trim_mps_cache,
    mpp_flash_available,
    mps_packed_i8_linear,
    mps_quantize_rowwise_i8,
    resolve_mps_checkpoint_mode,
)


def rope(pos: Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> Tensor:
    # MPS has no float64
    dt = torch.float32 if pos.device.type == "mps" else torch.float64
    if dt is torch.float32:
        pos = pos.to(dt)
    scale = torch.arange(0, dim, 2, dtype=dt, device=pos.device) / dim
    omega = 1.0 / ((theta * ntk) ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def ropeapply(xq: Tensor, xk: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    freqs = freqs[:, None, :, :, :]
    xq_ = freqs[..., 0] * xq_[..., 0] + freqs[..., 1] * xq_[..., 1]
    xk_ = freqs[..., 0] * xk_[..., 0] + freqs[..., 1] * xk_[..., 1]
    return xq_.reshape(*xq.shape).to(xq.dtype), xk_.reshape(*xk.shape).to(xk.dtype)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    scale: float | None = None,
    gqa: bool = False,
) -> Tensor:
    # cuDNN attention is NVIDIA-only, so hardcoding SDPBackend.CUDNN_ATTENTION
    # raises "No available kernel" on non-NVIDIA backends (AMD ROCm, Intel XPU,
    # Apple MPS). Pass a priority list instead: cuDNN is still preferred on
    # NVIDIA, and the dispatcher falls back to flash/efficient/math elsewhere.
    # (On ROCm gfx11xx the flash path needs
    # TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1; masked attention uses math.)
    with sdpa_kernel(
        [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ],
        set_priority=True,
    ):
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
        )
    return rearrange(x, "B H L D -> B L (H D)")


def _mask(mask: Tensor) -> Tensor:
    """Expand a (B, L) key-padding mask into a (B, 1, L, L) attention mask."""
    return mask.unsqueeze(1).unsqueeze(2) * mask.unsqueeze(1).unsqueeze(3)


def temb(
    t: Tensor,
    dim: int,
    period: float = 1e4,
    tfactor: float = 1e3,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(period)
        * torch.arange(half, dtype=torch.float32, device=device)
        / half
    )
    # t: (B,) -> args: (B, 1, half), so the embedding broadcasts as a per-sample vec.
    args = (t.float() * tfactor)[:, None, None] * freqs
    sin, cos = torch.sin(args), torch.cos(args)
    return torch.cat((cos, sin), dim=-1).to(dtype=dtype)


@dataclass
class SingleMMDiTConfig:
    features: int
    tdim: int
    txtdim: int
    heads: int
    multiplier: int
    layers: int
    patch: int
    channels: int
    bias: bool = False
    theta: float = 1e3
    kvheads: int | None = None
    txtlayers: int = 1
    txtheads: int = 20
    txtkvheads: int = 20

    @property
    def patch_size(self) -> int:
        # trainer probes config.patch_size for the dynamic-shift token count
        return self.patch


class SimpleModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(2, dim))
        self.multiplier = 2

    # vec (b d)
    def forward(self, vec: Tensor):
        out = vec + rearrange(self.lin, "two d -> 1 two d")
        scale, shift = out.chunk(self.multiplier, dim=1)
        return scale, shift


class DoubleSharedModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(6 * dim))

    # vec (b (6 d))
    def forward(self, vec: Tensor):
        out = vec + self.lin
        prescale, preshift, pregate, postscale, postshift, postgate = out.chunk(
            6, dim=-1
        )
        return prescale, preshift, pregate, postscale, postshift, postgate


class PositionalEncoding(torch.nn.Module):
    def __init__(self, dim, axdims: list[int], theta: float = 1e2, ntk: float = 1.0):
        super().__init__()
        self.axdims = axdims  # how to split the head dimension across the position axes
        self.theta = theta
        self.ntk = ntk

    def forward(self, pos: Tensor) -> Tensor:
        return torch.cat(
            [
                rope(pos[..., i], d, self.theta, self.ntk)
                for i, d in enumerate(self.axdims)
            ],
            dim=-3,
        )


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.qnorm(q), self.knorm(k), v


class RMSNorm(torch.nn.Module):
    def __init__(self, features: int, eps: float = 1e-05, device: torch.device = None):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = torch.nn.Parameter(
            torch.zeros(features, device=device, dtype=torch.float32)
        )
        self._cached_scale_f32: Tensor | None = None
        self._cached_scale_ptr: int = 0

    def _apply(self, fn, recurse=True):
        self._cached_scale_f32 = None
        self._cached_scale_ptr = 0
        return super()._apply(fn, recurse=recurse)

    def _get_scale_f32(self) -> Tensor:
        s = self.scale
        if s.dtype == torch.float32:
            return s
        ptr = s.data_ptr()
        cached = self._cached_scale_f32
        if cached is None or cached.device != s.device or self._cached_scale_ptr != ptr:
            cached = s.detach().float().contiguous()
            self._cached_scale_f32 = cached
            self._cached_scale_ptr = ptr
        return cached

    def forward(self, x: Tensor) -> Tensor:
        if (
            x.device.type == "mps"
            and x.dtype == torch.bfloat16
            and not self.scale.requires_grad
            and mpp_flash_available()
        ):
            return fused_rmsnorm_bf16(x, self._get_scale_f32(), self.eps)
        t, dtype = x.float(), x.dtype
        t = F.rms_norm(
            t, (self.features,), eps=self.eps, weight=(self.scale.float() + 1.0)
        )
        return t.to(dtype)


def _bind_packed_i8_linear_fallback(
    linear_mod: torch.nn.Linear,
    holder: torch.nn.Module,
    packed_attr: str,
    row_start: int,
    row_end: int,
) -> None:
    """Attach an autograd-capable INT8 linear fallback to `linear_mod` once its BF16 weight is freed.

    Handles mixed eval->train transitions where a `no_grad` preview packs the block weights to INT8
    and a subsequent training pass declines block super-fusion (e.g. active LoRA dropout, per-sample
    slider multipliers, 2D reference masks, mode toggling, or CPU/FP32 evaluation).
    """

    def _packed_linear_forward(x: Tensor) -> Tensor:
        pair = getattr(holder, packed_attr, None)
        if pair is None:
            return torch.nn.Linear.forward(linear_mod, x)
        wq_full, sw_full = pair
        wq = wq_full[row_start:row_end]
        sw = sw_full[row_start:row_end]
        qmode = getattr(holder, "_mps_base_quant_mode", None) or "w8a16"
        return mps_packed_i8_linear(x, wq, sw, mode=qmode)

    linear_mod._mps_i8_fallback = _packed_linear_forward
    cur_fn = linear_mod.forward
    if getattr(cur_fn, "__self__", None) is linear_mod:
        linear_mod.forward = _packed_linear_forward
        return
    for _ in range(8):
        owner = getattr(cur_fn, "__self__", None)
        if owner is None or not hasattr(owner, "org_forward"):
            break
        nxt = owner.org_forward
        if getattr(nxt, "__self__", None) is linear_mod or nxt is getattr(
            linear_mod, "_mps_i8_fallback", None
        ):
            owner.org_forward = _packed_linear_forward
            return
        cur_fn = nxt


class SwiGLU(torch.nn.Module):
    def __init__(
        self, features: int, multiplier: int, bias: bool = False, multiple: int = 128
    ):
        super().__init__()

        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)

        self.gate = torch.nn.Linear(features, mlpdim, bias=bias)
        self.up = torch.nn.Linear(features, mlpdim, bias=bias)
        self.down = torch.nn.Linear(mlpdim, features, bias=bias)
        self._packed_gu_weight: Tensor | None = None
        self._mps_base_quant_mode: str | None = None
        self._packed_gu_i8: tuple[Tensor, Tensor] | None = None
        self._packed_down_i8: tuple[Tensor, Tensor] | None = None

    def _ensure_packed_gu_down_i8(self) -> bool:
        if self._packed_gu_i8 is not None and self._packed_down_i8 is not None:
            return True
        mods = (self.gate, self.up, self.down)
        if any(
            m.bias is not None
            or m.weight.requires_grad
            or m.weight.device.type != "mps"
            or m.weight.dtype != torch.bfloat16
            or m.weight.numel() == 0
            for m in mods
        ):
            return False
        gu_cat = torch.cat((self.gate.weight.detach(), self.up.weight.detach()), dim=0).contiguous()
        m_gate = self.gate.weight.shape[0]
        m_up = self.up.weight.shape[0]
        m_down = self.down.weight.shape[0]
        self._packed_gu_i8 = mps_quantize_rowwise_i8(gu_cat)
        del gu_cat
        self._packed_down_i8 = mps_quantize_rowwise_i8(self.down.weight.detach())
        empty_bf = torch.empty((0,), dtype=torch.bfloat16, device="mps")
        with torch.no_grad():
            for m in mods:
                m.weight.data = empty_bf
                m._mps_packed_i8 = True
        _bind_packed_i8_linear_fallback(self.gate, self, "_packed_gu_i8", 0, m_gate)
        _bind_packed_i8_linear_fallback(self.up, self, "_packed_gu_i8", m_gate, m_gate + m_up)
        _bind_packed_i8_linear_fallback(self.down, self, "_packed_down_i8", 0, m_down)
        self._packed_gu_weight = None
        torch.mps.empty_cache()
        return True

    def _get_packed_gu_weight(self) -> Tensor | None:
        gw = self.gate.weight
        uw = self.up.weight
        if (
            gw.device.type != "mps"
            or gw.dtype != torch.bfloat16
            or uw.dtype != torch.bfloat16
            or gw.dim() != 2
            or uw.dim() != 2
            or gw.numel() == 0
            or uw.numel() == 0
            or gw.requires_grad
            or uw.requires_grad
            or self.gate.bias is not None
            or self.up.bias is not None
        ):
            return None
        packed = self._packed_gu_weight
        m = gw.shape[0]
        if (
            packed is None
            or packed.device != gw.device
            or packed.dtype != gw.dtype
            or gw.data_ptr() != packed.data_ptr()
            or uw.data_ptr() != packed[m:].data_ptr()
        ):
            packed = torch.cat((gw.detach(), uw.detach()), dim=0).contiguous()
            with torch.no_grad():
                gw.data = packed[:m]
                uw.data = packed[m:]
            self._packed_gu_weight = packed
            # Immediately release the freed individual weight blocks back to Metal so
            # packing 28 blocks never accumulates +10.5 GiB of uncoalesced pool slack.
            torch.mps.empty_cache()
        return packed

    def forward(self, x: Tensor) -> Tensor:
        if x.device.type == "mps" and x.dtype == torch.bfloat16 and mpp_flash_available():
            if self._mps_base_quant_mode in ("w8a8", "w8a16"):
                ch_g = extract_mps_fast_lora_chain_specs(self.gate, x)
                ch_u = extract_mps_fast_lora_chain_specs(self.up, x)
                ch_d = extract_mps_fast_lora_chain_specs(self.down, x)
                grad_ok = (not torch.is_grad_enabled()) or (
                    ch_g is not None and ch_u is not None and ch_d is not None
                    and len(ch_g) <= 1 and len(ch_u) <= 1 and len(ch_d) <= 1
                )
                if ch_g is not None and ch_u is not None and ch_d is not None and grad_ok:
                    if self._ensure_packed_gu_down_i8():
                        wq_gu, sw_gu = self._packed_gu_i8
                        wq_down, sw_down = self._packed_down_i8
                        return fused_packed_swiglu_gu_down_i8(
                            x,
                            wq_gu,
                            sw_gu,
                            wq_down,
                            sw_down,
                            self._mps_base_quant_mode,
                            ch_g,
                            ch_u,
                            ch_d,
                        )
            spec_g = extract_mps_fast_lora_spec(self.gate, x)
            spec_u = extract_mps_fast_lora_spec(self.up, x)
            if spec_g is not None and spec_u is not None:
                w_packed = self._get_packed_gu_weight()
                if w_packed is not None:
                    if (
                        self.down.bias is None
                        and not self.down.weight.requires_grad
                        and self.down.weight.dtype == torch.bfloat16
                    ):
                        spec_d = extract_mps_fast_lora_spec(self.down, x)
                        if spec_d is not None:
                            return fused_packed_swiglu_gu_down_bf16(
                                x,
                                w_packed,
                                self.down.weight,
                                spec_g,
                                spec_u,
                                spec_d,
                            )
                    return self.down(
                        fused_packed_swiglu_gu_bf16(x, w_packed, spec_g, spec_u)
                    )
        g = self.gate(x)
        u = self.up(x)
        if g.device.type == "mps" and g.dtype == torch.bfloat16 and mpp_flash_available():
            return self.down(fused_swiglu_bf16(g, u))
        return self.down(F.silu(g) * u)


class Attention(torch.nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: int = None, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads

        self.wq = torch.nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = torch.nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.gqa = self.heads != self.kvheads
        self.wo = torch.nn.Linear(dim, dim, bias=bias)
        self._packed_qkvg_weight: Tensor | None = None
        self._mps_base_quant_mode: str | None = None
        self._packed_qkvg_i8: tuple[Tensor, Tensor] | None = None
        self._packed_wo_i8: tuple[Tensor, Tensor] | None = None

    def _ensure_packed_qkvg_wo_i8(self) -> bool:
        if self._packed_qkvg_i8 is not None and self._packed_wo_i8 is not None:
            return True
        mods = (self.wq, self.wk, self.wv, self.gate, self.wo)
        if any(
            m.bias is not None
            or m.weight.requires_grad
            or m.weight.device.type != "mps"
            or m.weight.dtype != torch.bfloat16
            or m.weight.numel() == 0
            for m in mods
        ):
            return False
        q_d = self.wq.weight.shape[0]
        k_d = self.wk.weight.shape[0]
        v_d = self.wv.weight.shape[0]
        g_d = self.gate.weight.shape[0]
        o_d = self.wo.weight.shape[0]
        qkvg_cat = torch.cat(
            [m.weight.detach() for m in (self.wq, self.wk, self.wv, self.gate)], dim=0
        ).contiguous()
        self._packed_qkvg_i8 = mps_quantize_rowwise_i8(qkvg_cat)
        del qkvg_cat
        self._packed_wo_i8 = mps_quantize_rowwise_i8(self.wo.weight.detach())
        empty_bf = torch.empty((0,), dtype=torch.bfloat16, device="mps")
        with torch.no_grad():
            for m in mods:
                m.weight.data = empty_bf
                m._mps_packed_i8 = True
        _bind_packed_i8_linear_fallback(self.wq, self, "_packed_qkvg_i8", 0, q_d)
        _bind_packed_i8_linear_fallback(self.wk, self, "_packed_qkvg_i8", q_d, q_d + k_d)
        _bind_packed_i8_linear_fallback(self.wv, self, "_packed_qkvg_i8", q_d + k_d, q_d + k_d + v_d)
        _bind_packed_i8_linear_fallback(
            self.gate, self, "_packed_qkvg_i8", q_d + k_d + v_d, q_d + k_d + v_d + g_d
        )
        _bind_packed_i8_linear_fallback(self.wo, self, "_packed_wo_i8", 0, o_d)
        self._packed_qkvg_weight = None
        torch.mps.empty_cache()
        return True

    def _get_packed_qkvg_weight(self) -> Tensor | None:
        mods = (self.wq, self.wk, self.wv, self.gate)
        if any(
            m.weight.device.type != "mps"
            or m.weight.dtype != torch.bfloat16
            or m.weight.dim() != 2
            or m.weight.numel() == 0
            or m.weight.requires_grad
            or m.bias is not None
            for m in mods
        ):
            return None
        packed = self._packed_qkvg_weight
        q_d = self.wq.weight.shape[0]
        k_d = self.wk.weight.shape[0]
        v_d = self.wv.weight.shape[0]
        spans = (
            (0, q_d),
            (q_d, q_d + k_d),
            (q_d + k_d, q_d + k_d + v_d),
            (q_d + k_d + v_d, q_d + k_d + v_d + self.gate.weight.shape[0]),
        )
        if (
            packed is None
            or packed.device != self.wq.weight.device
            or packed.dtype != self.wq.weight.dtype
            or any(
                m.weight.data_ptr() != packed[s:e].data_ptr()
                for m, (s, e) in zip(mods, spans)
            )
        ):
            packed = torch.cat([m.weight.detach() for m in mods], dim=0).contiguous()
            with torch.no_grad():
                for m, (s, e) in zip(mods, spans):
                    m.weight.data = packed[s:e]
            self._packed_qkvg_weight = packed
            # Immediately release the 4 freed individual weight blocks back to Metal so
            # packing 28 blocks never accumulates +5.0 GiB of uncoalesced pool slack.
            torch.mps.empty_cache()
        return packed

    def forward(
        self,
        qkv: Tensor,
        freqs: Tensor | None = None,
        mask: Tensor | None = None,
        ref_span: tuple[int, int] | None = None,
        kv_capture: list | None = None,
        kv_cache: tuple[Tensor, Tensor] | None = None,
        use_metal_mpp: bool = False,
        valid_mask_1d: Tensor | None = None,
    ) -> Tensor:
        if (
            use_metal_mpp
            and self.gqa
            and self.heads == 4 * self.kvheads
            and self.headdim == 128
            and kv_capture is None
            and kv_cache is None
            and qkv.device.type == "mps"
            and qkv.dtype == torch.bfloat16
            and freqs is not None
            and qkv.ndim == 3
            and (qkv.shape[1] % 16) == 0
            and not self.qknorm.qnorm.scale.requires_grad
            and not self.qknorm.knorm.scale.requires_grad
        ):
            if self._mps_base_quant_mode in ("w8a8", "w8a16"):
                ch_q = extract_mps_fast_lora_chain_specs(self.wq, qkv)
                ch_k = extract_mps_fast_lora_chain_specs(self.wk, qkv)
                ch_v = extract_mps_fast_lora_chain_specs(self.wv, qkv)
                ch_g = extract_mps_fast_lora_chain_specs(self.gate, qkv)
                ch_o = extract_mps_fast_lora_chain_specs(self.wo, qkv)
                all_ch = (ch_q, ch_k, ch_v, ch_g, ch_o)
                grad_ok = (not torch.is_grad_enabled()) or all(
                    c is not None and len(c) <= 1 for c in all_ch
                )
                if all(c is not None for c in all_ch) and grad_ok:
                    if self._ensure_packed_qkvg_wo_i8():
                        wq_qkvg, sw_qkvg = self._packed_qkvg_i8
                        wq_wo, sw_wo = self._packed_wo_i8
                        return fused_packed_qkvg_attn_wo_i8(
                            qkv,
                            wq_qkvg,
                            sw_qkvg,
                            wq_wo,
                            sw_wo,
                            self._mps_base_quant_mode,
                            self.qknorm.qnorm._get_scale_f32(),
                            self.qknorm.knorm._get_scale_f32(),
                            freqs,
                            valid_mask_1d,
                            self.heads,
                            self.kvheads,
                            self.qknorm.qnorm.eps,
                            ch_q,
                            ch_k,
                            ch_v,
                            ch_g,
                            ch_o,
                        )
            spec_q = extract_mps_fast_lora_spec(self.wq, qkv)
            spec_k = extract_mps_fast_lora_spec(self.wk, qkv)
            spec_v = extract_mps_fast_lora_spec(self.wv, qkv)
            spec_g = extract_mps_fast_lora_spec(self.gate, qkv)
            if (
                spec_q is not None
                and spec_k is not None
                and spec_v is not None
                and spec_g is not None
            ):
                w_qkvg = self._get_packed_qkvg_weight()
                if w_qkvg is not None:
                    if (
                        self.wo.bias is None
                        and not self.wo.weight.requires_grad
                        and self.wo.weight.dtype == torch.bfloat16
                    ):
                        spec_wo = extract_mps_fast_lora_spec(self.wo, qkv)
                        if spec_wo is not None:
                            return fused_packed_qkvg_attn_wo_bf16(
                                qkv,
                                w_qkvg,
                                self.wo.weight,
                                self.qknorm.qnorm._get_scale_f32(),
                                self.qknorm.knorm._get_scale_f32(),
                                freqs,
                                valid_mask_1d,
                                self.heads,
                                self.kvheads,
                                self.qknorm.qnorm.eps,
                                spec_q,
                                spec_k,
                                spec_v,
                                spec_g,
                                spec_wo,
                            )
                    wo_in = fused_packed_qkvg_attn_bf16(
                        qkv,
                        w_qkvg,
                        self.qknorm.qnorm._get_scale_f32(),
                        self.qknorm.knorm._get_scale_f32(),
                        freqs,
                        valid_mask_1d,
                        self.heads,
                        self.kvheads,
                        self.qknorm.qnorm.eps,
                        spec_q,
                        spec_k,
                        spec_v,
                        spec_g,
                    )
                    return self.wo(wo_in)

        q, k, v, gate = self.wq(qkv), self.wk(qkv), self.wv(qkv), self.gate(qkv)

        if (
            use_metal_mpp
            and self.gqa
            and self.heads == 4 * self.kvheads
            and self.headdim == 128
            and kv_capture is None
            and kv_cache is None
            and q.device.type == "mps"
            and q.dtype == torch.bfloat16
        ):
            b, seqlen, _ = q.shape
            q = q.reshape(b, seqlen, self.heads, 128)
            k = k.reshape(b, seqlen, self.kvheads, 128)
            v = v.reshape(b, seqlen, self.kvheads, 128)
            q, k, v = self.qknorm(q, k, v)
            if freqs is not None:
                q, k = fused_rope_blhd(q, k, freqs)
            attn_out = flash_gqa_blhd(q, k, v, valid_mask=valid_mask_1d).reshape(
                b, seqlen, -1
            )
            return self.wo(attn_out * F.sigmoid(gate))

        q, k, v = (
            rearrange(q, "B L (H D) -> B H L D", H=self.heads),
            rearrange(k, "B L (H D) -> B H L D", H=self.kvheads),
            rearrange(v, "B L (H D) -> B H L D", H=self.kvheads),
        )

        q, k, v = self.qknorm(q, k, v)
        if freqs is not None:
            q, k = ropeapply(q, k, freqs)
        if kv_capture is not None and ref_span is not None:
            # Stash this block's post-RoPE ref K/V so later denoising steps can
            # run without the ref tokens in the sequence (clone: drop the view
            # into the full-sequence K/V so only the ref span stays alive).
            kv_capture.append(
                (
                    k[:, :, ref_span[0] : ref_span[1]].clone(),
                    v[:, :, ref_span[0] : ref_span[1]].clone(),
                )
            )
        if kv_cache is not None:
            # Cached ref K/V are already RoPE'd at their original positions.
            k = torch.cat((k, kv_cache[0]), dim=2)
            v = torch.cat((v, kv_cache[1]), dim=2)
        out = self.wo(attention(q, k, v, mask=mask, gqa=self.gqa) * F.sigmoid(gate))

        return out


class LastLayer(torch.nn.Module):
    def __init__(self, features: int, patch: int, channels: int):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = torch.nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x: Tensor, tvec: Tensor) -> Tensor:
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        x = self.linear(x)
        return x


class TextFusionBlock(torch.nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.prenorm(x), mask=mask)
        x = x + self.mlp(self.postnorm(x))

        return x


class TextFusionTransformer(torch.nn.Module):
    # num_txt_layers is the number of selected encoder hidden-state layers fed in
    # (projected down to 1), NOT the transformer depth — that's fixed at 2 + 2 blocks.
    def __init__(
        self,
        num_txt_layers: int,
        txt_dim: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.layerwise_blocks = torch.nn.ModuleList(
            [
                TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads)
                for _ in range(2)
            ]
        )
        self.projector = torch.nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = torch.nn.ModuleList(
            [
                TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads)
                for _ in range(2)
            ]
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), mask=None)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        # Collapse to 3D for the projector: a quantized (quanto) Linear's matmul
        # kernel only accepts 2D/3D activations, and this layer-axis projection
        # (n -> 1) otherwise feeds it a 4D (b, l, d, n) tensor.
        x = self.projector(x.reshape(b * l, d, n))
        x = x.reshape(b, l, d)

        for block in self.refiner_blocks:
            x = block(x, mask=mask)

        return x


class SingleStreamBlock(nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        freqs: Tensor,
        mask: Tensor | None = None,
        ref_span: tuple[int, int] | None = None,
        kv_capture: list | None = None,
        kv_cache: tuple[Tensor, Tensor] | None = None,
        use_metal_mpp: bool = False,
        valid_mask_1d: Tensor | None = None,
    ) -> Tensor:
        attn_kwargs = dict(
            ref_span=ref_span,
            kv_capture=kv_capture,
            kv_cache=kv_cache,
            use_metal_mpp=use_metal_mpp,
            valid_mask_1d=valid_mask_1d,
        )
        # ``vec`` is the (B, 1, 6*features) modulation input, or a tuple
        # ``(vec, refvec, split)`` for reference-image conditioning: tokens
        # ``[:split]`` (text + noisy image) are modulated with ``vec`` while
        # tokens ``[split:]`` (clean reference tokens) use ``refvec`` built from
        # t=0 (ComfyUI Kontext "index_timestep_zero"). Applied per span rather
        # than materializing a per-token (B, L, 6*features) tensor.
        if isinstance(vec, tuple):
            vec, refvec, split = vec
            m = self.mod(vec)
            r = self.mod(refvec)

            def mod(h, scale, shift):
                return torch.cat(
                    (
                        (1 + m[scale]) * h[:, :split] + m[shift],
                        (1 + r[scale]) * h[:, split:] + r[shift],
                    ),
                    dim=1,
                )

            def gate(h, g):
                return torch.cat((m[g] * h[:, :split], r[g] * h[:, split:]), dim=1)

            x = x + gate(
                self.attn(mod(self.prenorm(x), 0, 1), freqs, mask, **attn_kwargs), 2
            )
            x = x + gate(self.mlp(mod(self.postnorm(x), 3, 4)), 5)
            return x

        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if (
            use_metal_mpp
            and x.device.type == "mps"
            and x.dtype == torch.bfloat16
            and x.ndim == 3
            and prescale.shape == (x.shape[0], 1, x.shape[2])
            and not self.prenorm.scale.requires_grad
            and not self.postnorm.scale.requires_grad
        ):
            h_attn = fused_rmsnorm_mod_bf16(
                x,
                self.prenorm._get_scale_f32(),
                prescale,
                preshift,
                self.prenorm.eps,
            )
            x = fused_gated_residual_bf16(
                x, self.attn(h_attn, freqs, mask, **attn_kwargs), pregate
            )
            h_mlp = fused_rmsnorm_mod_bf16(
                x,
                self.postnorm._get_scale_f32(),
                postscale,
                postshift,
                self.postnorm.eps,
            )
            x = fused_gated_residual_bf16(x, self.mlp(h_mlp), postgate)
            return x

        x = x + pregate * self.attn(
            (1 + prescale) * self.prenorm(x) + preshift, freqs, mask, **attn_kwargs
        )
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)

        return x


class SingleStreamDiT(nn.Module, OstrisModelMixin):
    def get_offload_ignore_modules(self):
        # modulation modules hold tiny live state the offloader must not page
        return [
            module
            for module in self.modules()
            if isinstance(module, (SimpleModulation, DoubleSharedModulation))
        ]

    def __init__(self, config: SingleMMDiTConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self._rope_freqs_cache: OrderedDict = OrderedDict()
        self._last_mps_bucket_len: int | None = None
        self._last_mps_ckpt_mode: str | None = None
        self._mps_base_quant_mode: str | None = None

        headdim = config.features // config.heads
        axes = [
            headdim - 12 * (headdim // 16),
            6 * (headdim // 16),
            6 * (headdim // 16),
        ]
        assert sum(axes) == headdim, f"sum(axes) = {sum(axes)}, headdim = {headdim}"
        assert all(a % 2 == 0 for a in axes), f"axes = {axes}"

        self.posemb = PositionalEncoding(
            config.features, axes, theta=config.theta, ntk=1.0
        )
        self.first = nn.Linear(
            config.channels * config.patch**2, config.features, bias=True
        )

        self.blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    config.features,
                    config.heads,
                    config.multiplier,
                    config.bias,
                    config.kvheads,
                )
                for _ in range(config.layers)
            ]
        )
        self.tmlp = nn.Sequential(
            nn.Linear(config.tdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.txtfusion = TextFusionTransformer(
            config.txtlayers,
            config.txtdim,
            config.txtheads,
            config.multiplier,
            config.bias,
            config.txtkvheads,
        )
        self.txtmlp = nn.Sequential(
            RMSNorm(config.txtdim),
            nn.Linear(config.txtdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.last = LastLayer(config.features, config.patch, config.channels)

        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"), nn.Linear(config.features, config.features * 6)
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def enable_mps_base_quant(self, mode: str | None) -> None:
        """Enable opt-in M5 MPP INT8 frozen-base packing (`'w8a16'` or `'w8a8'`) on `self.blocks`."""
        norm = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
        if norm in ("none", "bf16", "off", "false", "0"):
            norm = None
        elif norm in ("int8", "qint8", "w8a16_int8"):
            norm = "w8a16"
        elif norm in ("w8a8_int8", "fast_int8"):
            norm = "w8a8"
        elif norm not in (None, "w8a16", "w8a8"):
            raise ValueError(f"Unsupported mps_base_quant mode: {mode!r} (expected 'w8a16', 'w8a8', or None)")
        if norm is None and self.count_packed_mps_i8_projections() > 0:
            raise RuntimeError(
                "Cannot revert mps_base_quant to BF16 after INT8 packing has already released "
                "BF16 base weights; switch between 'w8a16' and 'w8a8' or reload the model."
            )
        self._mps_base_quant_mode = norm
        for blk in self.blocks:
            blk.attn._mps_base_quant_mode = norm
            blk.mlp._mps_base_quant_mode = norm

    def count_packed_mps_i8_projections(self) -> int:
        return sum(1 for m in self.modules() if getattr(m, "_mps_packed_i8", False))

    def _apply(self, fn, recurse=True):
        probe = torch.empty((0,), device=self.first.weight.device, dtype=self.first.weight.dtype)
        moved_or_cast = fn(probe) is not probe
        if moved_or_cast:
            self._rope_freqs_cache.clear()
        for mod in self.modules():
            if moved_or_cast:
                if hasattr(mod, "_packed_gu_weight"):
                    mod._packed_gu_weight = None
                if hasattr(mod, "_packed_qkvg_weight"):
                    mod._packed_qkvg_weight = None
            for attr in ("_packed_gu_i8", "_packed_down_i8", "_packed_qkvg_i8", "_packed_wo_i8"):
                pair = getattr(mod, attr, None)
                if pair is not None:
                    wq, sw = pair
                    wq_new = fn(wq)
                    sw_new = (
                        sw
                        if sw.device == wq_new.device and sw.dtype == torch.float32
                        else sw.to(device=wq_new.device, dtype=torch.float32)
                    )
                    setattr(mod, attr, (wq_new, sw_new))
        return super()._apply(fn, recurse=recurse)

    def enable_gradient_checkpointing(self, mode=True):
        self.gradient_checkpointing = mode

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def forward(
        self,
        img: Tensor,
        context: Tensor,
        t: Tensor,
        pos: Tensor,
        mask: Tensor | None = None,
        reflen: int = 0,
        isolate_refs: bool = False,
        ref_kv_capture: list | None = None,
        ref_kv_cache: tuple[list, Tensor] | None = None,
        pos_cache_key: tuple | None = None,
        all_tokens_valid: bool = False,
    ) -> Tensor:
        img = self.first(img)
        t = self.tmlp(temb(t, self.config.tdim, device=img.device, dtype=img.dtype))
        tvec = self.tproj(t)

        txtmask = _mask(mask[:, : context.shape[1]])

        context = self.txtfusion(context, mask=txtmask)
        context = self.txtmlp(context)

        txtlen, imglen = context.shape[1], img.shape[1]
        combined = torch.cat((context, img), dim=1)

        blockvec = tvec
        if reflen > 0:
            # The last ``reflen`` image tokens are clean reference tokens: they
            # get t=0 modulation (ComfyUI Kontext "index_timestep_zero") while
            # text + noisy image tokens keep the real t. Padding tokens fall in
            # the t=0 span, but they are masked from attention and sliced off
            # the output, so their values never matter.
            t0 = self.tmlp(
                temb(
                    torch.zeros_like(t[:, 0, 0]),
                    self.config.tdim,
                    device=img.device,
                    dtype=img.dtype,
                )
            )
            blockvec = (tvec, self.tproj(t0), txtlen + imglen - reflen)

        kvheads = (
            self.config.kvheads if self.config.kvheads is not None else self.config.heads
        )
        headdim = self.config.features // self.config.heads
        use_metal_fast = (
            combined.device.type == "mps"
            and combined.dtype == torch.bfloat16
            and headdim == 128
            and self.config.heads == 4 * kvheads
            and ref_kv_capture is None
            and ref_kv_cache is None
            and not (reflen > 0 and isolate_refs)
            and mpp_flash_available()
        )

        if use_metal_fast:
            orig_fulllen = combined.shape[1]
            # Pad combined sequence to a 32-token multiple (`pad_text_features` already
            # buckets MPS captions to 64 tokens, so 1024^2 lands directly on 4160 with
            # zero F.pad copy while non-64-aligned image buckets align to BQ=32).
            _pad16 = (-orig_fulllen) % 32
            if _pad16 > 0:
                combined = F.pad(combined, (0, 0, 0, _pad16))
                pos = F.pad(pos, (0, 0, 0, _pad16))
                if mask is not None:
                    mask = F.pad(mask, (0, _pad16), value=False)
                else:
                    mask = F.pad(
                        torch.ones(
                            (combined.shape[0], orig_fulllen),
                            dtype=torch.bool,
                            device=combined.device,
                        ),
                        (0, _pad16),
                        value=False,
                    )
                all_tokens_valid = False

            seq_len = combined.shape[1]
            if (
                self._last_mps_bucket_len is not None
                and self._last_mps_bucket_len != seq_len
            ):
                maybe_trim_mps_cache()
            self._last_mps_bucket_len = seq_len

            valid_1d = (
                None
                if all_tokens_valid
                else (
                    mask.to(dtype=torch.uint8).contiguous()
                    if mask is not None
                    else None
                )
            )
            if pos_cache_key is not None:
                cache_key = (
                    pos.device.type,
                    pos.device.index,
                    self.posemb.theta,
                    self.posemb.ntk,
                    pos_cache_key,
                )
                freqs = self._rope_freqs_cache.get(cache_key)
                if freqs is None or freqs.device != pos.device:
                    freqs = self.posemb(pos)
                    self._rope_freqs_cache[cache_key] = freqs
                    while len(self._rope_freqs_cache) > 32:
                        self._rope_freqs_cache.popitem(last=False)
                else:
                    self._rope_freqs_cache.move_to_end(cache_key)
            else:
                freqs = self.posemb(pos)

            ckpt_mode = (
                resolve_mps_checkpoint_mode(
                    self.gradient_checkpointing,
                    combined.shape[0] * seq_len,
                    True,
                    len(self.blocks),
                    prev_mode=self._last_mps_ckpt_mode,
                )
                if torch.is_grad_enabled()
                else "none"
            )
            if torch.is_grad_enabled():
                prev = self._last_mps_ckpt_mode
                if (
                    prev is not None
                    and _CKPT_MODE_RANK.get(ckpt_mode, 0)
                    < _CKPT_MODE_RANK.get(prev, 0)
                ):
                    maybe_trim_mps_cache(slack_bytes=4 * (1024 ** 3))
                self._last_mps_ckpt_mode = ckpt_mode
            for idx, block in enumerate(self.blocks):
                use_ckpt = is_mps_block_checkpointed(ckpt_mode, idx)
                if use_ckpt:
                    combined = checkpoint(
                        block,
                        combined,
                        blockvec,
                        freqs,
                        None,
                        use_metal_mpp=True,
                        valid_mask_1d=valid_1d,
                        use_reentrant=False,
                    )
                else:
                    combined = block(
                        combined,
                        blockvec,
                        freqs,
                        None,
                        use_metal_mpp=True,
                        valid_mask_1d=valid_1d,
                    )

            final = self.last(combined, t)
            return final[:, txtlen : txtlen + imglen - reflen, :]

        # Pad combined sequence to a multiple of 256 to stabilize compiled kernel shapes.
        fulllen = combined.shape[1]
        _padlen = (-fulllen) % 256
        if _padlen > 0:
            combined = F.pad(combined, (0, 0, 0, _padlen))
            mask = F.pad(mask, (0, _padlen), value=False)
            pos = F.pad(pos, (0, 0, 0, _padlen))

        padmask = mask  # (B, L) key-padding mask, incl. the 256-alignment pad
        mask = _mask(mask)

        if reflen > 0 and isolate_refs:
            # Asymmetric attention (OminiControl2-style "feature reuse"): ref
            # queries attend only to ref keys, while text + noisy queries still
            # see everything. Combined with the t=0 modulation above, ref hidden
            # states become independent of t and of the noisy tokens, so their
            # per-layer K/V can be computed once and cached across denoising
            # steps at inference. Changes attention flow vs the base model, so
            # it needs to be trained in.
            split = txtlen + imglen - reflen
            is_ref = torch.zeros(
                combined.shape[1], dtype=torch.bool, device=combined.device
            )
            is_ref[split : split + reflen] = True
            mask = mask & (~is_ref[:, None] | is_ref[None, :])

        # Ref K/V caching (inference-only; requires isolate_refs so the cached
        # features are step-invariant). Capture mode: this pass has the refs in
        # the sequence and records each block's post-RoPE ref K/V. Reuse mode:
        # the refs are dropped from the sequence (reflen == 0) and the cached
        # K/V are appended as extra attention keys instead.
        ref_span = None
        if ref_kv_capture is not None and reflen > 0:
            assert isolate_refs, "ref K/V capture requires isolate_refs"
            split = txtlen + imglen - reflen
            ref_span = (split, split + reflen)

        blockcaches = [None] * len(self.blocks)
        if ref_kv_cache is not None:
            blockcaches, refmask = ref_kv_cache
            # live queries may attend a cached ref key wherever that ref token
            # is real (refmask right-pads samples with fewer ref tokens)
            extra = padmask.unsqueeze(1).unsqueeze(3) & refmask.unsqueeze(1).unsqueeze(2)
            mask = torch.cat((mask, extra), dim=3)

        freqs = self.posemb(pos)

        if combined.device.type == "mps" and torch.is_grad_enabled():
            fallback_ckpt = resolve_mps_checkpoint_mode(
                self.gradient_checkpointing,
                combined.shape[0] * combined.shape[1],
                False,
                len(self.blocks),
            )
        else:
            fallback_ckpt = (
                "full"
                if (
                    bool(self.gradient_checkpointing)
                    and self.gradient_checkpointing != "none"
                    and torch.is_grad_enabled()
                )
                else "none"
            )

        for idx, (block, blockkv) in enumerate(zip(self.blocks, blockcaches)):
            use_ckpt = fallback_ckpt == "full" or (
                fallback_ckpt == "stride_2" and idx % 2 == 0
            )
            if use_ckpt:
                combined = checkpoint(
                    block,
                    combined,
                    blockvec,
                    freqs,
                    mask,
                    use_reentrant=False,
                )
            else:
                combined = block(
                    combined,
                    blockvec,
                    freqs,
                    mask,
                    ref_span=ref_span,
                    kv_capture=ref_kv_capture,
                    kv_cache=blockkv,
                )

        final = self.last(combined, t)
        output = final[:, txtlen : txtlen + imglen - reflen, :]

        return output
