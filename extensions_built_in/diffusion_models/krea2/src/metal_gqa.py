"""Apple M5 MetalPerformancePrimitives (mpp::tensor_ops) 4:1 GQA FlashAttention,
fused orthogonal RoPE, fused SwiGLU, and RAM-aware checkpointing policy for Krea 2.

Operates directly on token-major BLHD BF16 tensors (`[B, L, HQ, 128]` / `[B, L, HK, 128]`
with `HQ == 4 * HK`), saving only `(Q, K, V, O, LSE)` for backward and avoiding 4D mask
materialization, `repeat_interleave(4)` KV expansion, and extra `silu(gate)` / unrotated
`Q, K` autograd buffers.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import platform
import subprocess
from typing import Optional, Union

import torch
import torch.nn.functional as F


@lru_cache(maxsize=2)
def _compiled_library(has_mask: int):
    source_path = Path(__file__).with_name("flash_train_mpp.metal")
    header = f"#define HAS_MASK {1 if has_mask else 0}\n"
    return torch.mps.compile_shader(header + source_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _dummy_mask() -> torch.Tensor:
    return torch.ones((1,), dtype=torch.uint8, device="mps")


@lru_cache(maxsize=1)
def mpp_flash_available() -> bool:
    """Return True when running on macOS 26+ with functional M5 mpp::tensor_ops."""
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return False
    ver = platform.mac_ver()[0]
    if not ver:
        return False
    try:
        major = int(ver.split(".")[0])
    except ValueError:
        return False
    if major < 26:
        return False
    try:
        lib = _compiled_library(0)
        q = torch.zeros((1, 16, 4, 128), dtype=torch.bfloat16, device="mps")
        kv = torch.zeros((1, 16, 1, 128), dtype=torch.bfloat16, device="mps")
        out = torch.empty_like(q)
        lse = torch.empty((1, 4, 16), dtype=torch.float32, device="mps")
        lib.flash_gqa_fwd_lse(
            q, kv, kv, _dummy_mask(), out, lse, 16, 1,
            threads=(128, 1, 1),
            group_size=(128, 1, 1),
        )
        torch.mps.synchronize()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def macos_total_ram_bytes() -> int:
    try:
        raw = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(raw)
    except Exception:
        return 0


class _MachVMStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


@lru_cache(maxsize=1)
def _mach_vm_handle():
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    page_size = ctypes.c_ulong(0)
    host = libc.mach_host_self()
    libc.host_page_size(host, ctypes.byref(page_size))
    return libc, host, int(page_size.value or 16384)


def macos_available_ram_bytes() -> Optional[int]:
    """Return unallocated + purgeable system RAM bytes via Mach HOST_VM_INFO64 (~8 us)."""
    try:
        libc, host, page_size = _mach_vm_handle()
        stats = _MachVMStatistics64()
        count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int32))
        if libc.host_statistics64(host, 4, ctypes.byref(stats), ctypes.byref(count)) != 0:
            return None
        pages = int(stats.free_count) + int(stats.speculative_count) + int(stats.purgeable_count)
        return pages * page_size
    except Exception:
        return None


def mps_usable_activation_headroom_gib() -> Optional[float]:
    """Estimate GiB safely usable for saved activations without swap or IOGPU paging."""
    if not torch.backends.mps.is_available():
        return None
    try:
        active = int(torch.mps.current_allocated_memory())
        driver = int(torch.mps.driver_allocated_memory())
        rec_max = int(torch.mps.recommended_max_memory())
        mps_pool_free = max(0, driver - active)
        metal_headroom = max(0, rec_max - active)
        sys_free = macos_available_ram_bytes()
        if sys_free is None:
            return metal_headroom / float(1024 ** 3)
        return min(sys_free + mps_pool_free, metal_headroom) / float(1024 ** 3)
    except Exception:
        return None


def resolve_mps_checkpoint_mode(
    requested_mode: Union[bool, str, None],
    batch_tokens: int,
    use_mpp_fast: bool,
    num_layers: int,
) -> str:
    """Resolve per-forward MPS activation checkpointing mode ('none', 'stride_2', 'full').

    Safety contract:
      1. If a full-size backbone (`num_layers >= 16`) falls back off the M5 MPP GQA kernel on
         MPS, force `'full'` checkpointing so stock `MATH` SDPA (~3.8 GiB/block) never OOMs.
      2. Under `'auto'`, keep 96 GB desktop Macs on `'stride_2'` (~44–46 GiB total driver, leaving
         ~50 GB free for macOS, apps, and sibling GPU jobs) rather than `'none'` (~56–58 GiB),
         reserving `'none'` under `'auto'` for >=128 GB Macs with >=48 GiB activation headroom.
      3. If concurrent desktop/GPU workloads drop live activation headroom below 30 GiB, step
         down automatically from `'stride_2'` to `'full'` (~30 GiB total driver) to prevent swap.
    """
    if not use_mpp_fast:
        if num_layers >= 16:
            return "full"
        if requested_mode is False or requested_mode == "none":
            return "none"
        return "full" if requested_mode else "none"

    if requested_mode is True or requested_mode == "full":
        return "full"
    if requested_mode == "stride_2":
        return "stride_2"
    if requested_mode is False or requested_mode == "none":
        return "none"

    # requested_mode in ("auto", None) or unrecognized string
    ram_gib = macos_total_ram_bytes() / float(1024 ** 3)
    headroom_gib = mps_usable_activation_headroom_gib()

    if (
        ram_gib >= 120.0
        and batch_tokens <= 4800
        and (headroom_gib is None or headroom_gib >= 48.0)
    ):
        return "none"
    if (
        ram_gib >= 60.0
        and batch_tokens <= 9600
        and (headroom_gib is None or headroom_gib >= 30.0)
    ):
        return "stride_2"
    return "full"


def maybe_trim_mps_cache(slack_bytes: int = 4 * (1024 ** 3)) -> None:
    """Trim idle MPS pool pages on sequence-length bucket transitions when slack >= threshold."""
    if not torch.backends.mps.is_available():
        return
    try:
        driver = torch.mps.driver_allocated_memory()
        active = torch.mps.current_allocated_memory()
        if driver - active >= slack_bytes:
            torch.mps.empty_cache()
    except Exception:
        pass


def _run_flash_gqa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D BLHD tensors for q, k, v")
    bsz, orig_len, hq, dim = q.shape
    _, k_len, hk, k_dim = k.shape
    if k_len != orig_len or v.shape != k.shape:
        raise ValueError("Expected matching sequence lengths and k/v shapes")
    if dim != 128 or k_dim != 128 or hq != 4 * hk:
        raise ValueError(f"Expected D=128 and HQ == 4*HK, got HQ={hq}, HK={hk}, D={dim}")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("Expected bfloat16 q, k, v")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()

    pad16 = (-orig_len) % 16
    has_mask = valid_mask is not None or pad16 > 0

    if valid_mask is not None:
        if valid_mask.shape != (bsz, orig_len):
            raise ValueError(
                f"Expected valid_mask of shape {(bsz, orig_len)}, got {tuple(valid_mask.shape)}"
            )
        mask_u8 = valid_mask.to(dtype=torch.uint8).contiguous()
    elif pad16 > 0:
        mask_u8 = torch.ones((bsz, orig_len), dtype=torch.uint8, device=q.device)
    else:
        mask_u8 = None

    if pad16 > 0:
        q_c = F.pad(q_c, (0, 0, 0, 0, 0, pad16))
        k_c = F.pad(k_c, (0, 0, 0, 0, 0, pad16))
        v_c = F.pad(v_c, (0, 0, 0, 0, 0, pad16))
        mask_u8 = F.pad(mask_u8, (0, pad16), value=0).contiguous()

    padded_len = q_c.shape[1]
    num_tiles = padded_len // 16
    out = torch.empty_like(q_c)
    lse = torch.empty((bsz, hq, padded_len), dtype=torch.float32, device=q.device)
    mask_buf = mask_u8 if has_mask else _dummy_mask()

    lib = _compiled_library(1 if has_mask else 0)
    lib.flash_gqa_fwd_lse(
        q_c,
        k_c,
        v_c,
        mask_buf,
        out,
        lse,
        padded_len,
        hk,
        threads=(128 * num_tiles, hk, bsz),
        group_size=(128, 1, 1),
    )
    return q_c, k_c, v_c, out, lse, mask_u8, orig_len, padded_len, pad16, hk, hq, has_mask


class _FlashGQATrainFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        (
            q_c,
            k_c,
            v_c,
            out,
            lse,
            mask_u8,
            orig_len,
            padded_len,
            pad16,
            hk,
            hq,
            has_mask,
        ) = _run_flash_gqa_fwd(q, k, v, valid_mask)

        ctx.orig_len = orig_len
        ctx.padded_len = padded_len
        ctx.pad16 = pad16
        ctx.hk = hk
        ctx.hq = hq
        ctx.has_mask = has_mask
        if has_mask:
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, mask_u8)
        else:
            ctx.save_for_backward(q_c, k_c, v_c, out, lse)

        return out[:, :orig_len] if pad16 > 0 else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_mask:
            q_c, k_c, v_c, out, lse, mask_u8 = ctx.saved_tensors
            mask_buf = mask_u8
        else:
            q_c, k_c, v_c, out, lse = ctx.saved_tensors
            mask_buf = _dummy_mask()

        bsz = q_c.shape[0]
        padded_len = ctx.padded_len
        pad16 = ctx.pad16
        hk = ctx.hk
        hq = ctx.hq

        do_c = grad_out.to(dtype=torch.bfloat16).contiguous()
        if pad16 > 0:
            do_c = F.pad(do_c, (0, 0, 0, 0, 0, pad16))

        delta = torch.empty((bsz, hq, padded_len), dtype=torch.float32, device=q_c.device)
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)

        num_tiles = padded_len // 16
        num_kv_groups = (padded_len + 63) // 64
        lib = _compiled_library(1 if ctx.has_mask else 0)

        lib.flash_gqa_bwd_delta(
            do_c,
            out,
            mask_buf,
            delta,
            padded_len,
            hq,
            threads=(32 * padded_len, hq, bsz),
            group_size=(32, 1, 1),
        )
        lib.flash_gqa_bwd_dkv(
            q_c,
            k_c,
            v_c,
            do_c,
            lse,
            delta,
            mask_buf,
            dk,
            dv,
            padded_len,
            hk,
            threads=(128 * num_kv_groups, hk, bsz),
            group_size=(128, 1, 1),
        )
        lib.flash_gqa_bwd_dq(
            q_c,
            k_c,
            v_c,
            do_c,
            lse,
            delta,
            mask_buf,
            dq,
            padded_len,
            hk,
            threads=(128 * num_tiles, hk, bsz),
            group_size=(128, 1, 1),
        )

        if pad16 > 0:
            orig_len = ctx.orig_len
            dq = dq[:, :orig_len]
            dk = dk[:, :orig_len]
            dv = dv[:, :orig_len]

        return dq, dk, dv, None


def flash_gqa_blhd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run M5 MPP 4:1 GQA FlashAttention on BLHD BF16 tensors (with direct eval fast path)."""
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad or v.requires_grad):
        _, _, _, out, _, _, orig_len, _, pad16, _, _, _ = _run_flash_gqa_fwd(q, k, v, valid_mask)
        return out[:, :orig_len] if pad16 > 0 else out
    return _FlashGQATrainFn.apply(q, k, v, valid_mask)


def _run_rope_blhd(q: torch.Tensor, k: torch.Tensor, freqs: torch.Tensor, inv: int):
    qc = q.contiguous()
    kc = k.contiguous()
    fc = freqs.contiguous()
    qo = torch.empty_like(qc)
    ko = torch.empty_like(kc)
    bsz, seqlen, hq, _ = qc.shape
    hk = kc.shape[2]
    tot = bsz * seqlen
    lib = _compiled_library(0)
    lib.rope_qk_blhd(
        qc,
        kc,
        fc,
        qo,
        ko,
        tot,
        hq,
        hk,
        inv,
        threads=(64, tot * (hq + hk), 1),
        group_size=(64, 4, 1),
    )
    return qo, ko, fc, hq, hk, tot


class _FusedRoPEBLHDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, freqs: torch.Tensor):
        qo, ko, fc, hq, hk, tot = _run_rope_blhd(q, k, freqs, 0)
        ctx.save_for_backward(fc)
        ctx.hq = hq
        ctx.hk = hk
        ctx.tot = tot
        return qo, ko

    @staticmethod
    def backward(ctx, dqo: torch.Tensor, dko: torch.Tensor):
        (fc,) = ctx.saved_tensors
        dqc = dqo.to(dtype=torch.bfloat16).contiguous()
        dkc = dko.to(dtype=torch.bfloat16).contiguous()
        dq = torch.empty_like(dqc)
        dk = torch.empty_like(dkc)
        lib = _compiled_library(0)
        lib.rope_qk_blhd(
            dqc,
            dkc,
            fc,
            dq,
            dk,
            ctx.tot,
            ctx.hq,
            ctx.hk,
            1,
            threads=(64, ctx.tot * (ctx.hq + ctx.hk), 1),
            group_size=(64, 4, 1),
        )
        return dq, dk, None


def fused_rope_blhd(q: torch.Tensor, k: torch.Tensor, freqs: torch.Tensor):
    """Exact orthogonal RoPE forward+backward on BLHD BF16 Q and K saving only freqs."""
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
        qo, ko, _, _, _, _ = _run_rope_blhd(q, k, freqs, 0)
        return qo, ko
    return _FusedRoPEBLHDFn.apply(q, k, freqs)


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gc = gate.contiguous()
        uc = up.contiguous()
        out = torch.empty_like(gc)
        n = gc.numel()
        lib = _compiled_library(0)
        lib.swiglu_fwd_bf16(gc, uc, out, n, threads=(n, 1, 1), group_size=(256, 1, 1))
        ctx.save_for_backward(gc, uc)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gc, uc = ctx.saved_tensors
        dc = dout.to(dtype=torch.bfloat16).contiguous()
        dg = torch.empty_like(gc)
        du = torch.empty_like(uc)
        n = gc.numel()
        lib = _compiled_library(0)
        lib.swiglu_bwd_bf16(dc, gc, uc, dg, du, n, threads=(n, 1, 1), group_size=(256, 1, 1))
        return dg, du


def fused_swiglu_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """BF16 SwiGLU forward+backward saving only (gate, up) without extra silu(gate) buffer."""
    if not torch.is_grad_enabled() or not (gate.requires_grad or up.requires_grad):
        gc = gate.contiguous()
        uc = up.contiguous()
        out = torch.empty_like(gc)
        n = gc.numel()
        _compiled_library(0).swiglu_fwd_bf16(
            gc, uc, out, n, threads=(n, 1, 1), group_size=(256, 1, 1)
        )
        return out
    return _FusedSwiGLUFn.apply(gate, up)
