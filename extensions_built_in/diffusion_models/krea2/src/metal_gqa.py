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
    """Return unallocated + purgeable + clean file-cache RAM bytes via Mach HOST_VM_INFO64 (~8 us).

    Includes `external_page_count` (clean file-backed unified-memory cache such as recently
    written checkpoint files, which macOS reclaims at zero swap cost) while excluding
    `internal_page_count` (anonymous memory belonging to running apps).
    """
    try:
        libc, host, page_size = _mach_vm_handle()
        stats = _MachVMStatistics64()
        count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int32))
        if libc.host_statistics64(host, 4, ctypes.byref(stats), ctypes.byref(count)) != 0:
            return None
        # Note: Darwin HOST_VM_INFO64 `free_count` already includes `speculative_count`.
        pages = (
            int(stats.free_count)
            + int(stats.purgeable_count)
            + int(stats.external_page_count)
        )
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


_CKPT_MODE_RANK = {
    "full": 0,
    "inv_stride_3": 1,
    "stride_2": 2,
    "stride_3": 3,
    "stride_4": 4,
    "stride_7": 5,
    "none": 6,
}


def is_mps_block_checkpointed(ckpt_mode: str, block_idx: int) -> bool:
    """Return whether `block_idx` should use activation checkpointing under `ckpt_mode`."""
    if ckpt_mode == "none":
        return False
    if ckpt_mode == "full":
        return True
    if ckpt_mode == "stride_7":
        return (block_idx % 7) == 0  # 4 / 28 checkpointed, 24 uncheckpointed
    if ckpt_mode == "stride_4":
        return (block_idx % 4) == 0  # 7 / 28 checkpointed, 21 uncheckpointed
    if ckpt_mode == "stride_3":
        return (block_idx % 3) == 0  # 10 / 28 checkpointed, 18 uncheckpointed
    if ckpt_mode == "stride_2":
        return (block_idx % 2) == 0  # 14 / 28 checkpointed, 14 uncheckpointed
    if ckpt_mode == "inv_stride_3":
        return (block_idx % 3) != 2  # 19 / 28 checkpointed, 9 uncheckpointed
    return True


def resolve_mps_checkpoint_mode(
    requested_mode: Union[bool, str, None],
    batch_tokens: int,
    use_mpp_fast: bool,
    num_layers: int,
    prev_mode: Optional[str] = None,
) -> str:
    """Resolve per-forward MPS activation checkpointing mode across calibrated memory tiers.

    Safety contract:
      1. If a full-size backbone (`num_layers >= 16`) falls back off the M5 MPP GQA kernel on
         MPS, force `'full'` checkpointing so stock `MATH` SDPA (~3.8 GiB/block) never OOMs.
      2. Under `'auto'`, `mps_usable_activation_headroom_gib()` measures post-weight-load
         headroom (`sys_free + mps_pool_free`, so the 24.6 GiB base weights + optimizer are
         already accounted for). With fused Wo/Down packed blocks (~0.65 GiB saved per
         uncheckpointed block at 1024^2), select the fastest tier that keeps >= 6 GiB of
         untouched free physical RAM (`stride_7` -> `stride_4` -> `stride_3` -> `stride_2`
         -> `inv_stride_3` -> `full`), reserving `'none'` under `'auto'` for >=120 GiB Macs.
      3. Apply 1.5 GiB downward hysteresis on `prev_mode` so minor desktop allocation blips
         do not oscillate checkpoint tiers mid-run while genuine memory pressure steps down
         immediately.
    """
    if not use_mpp_fast:
        if num_layers >= 16:
            return "full"
        if requested_mode is False or requested_mode == "none":
            return "none"
        return "full" if requested_mode else "none"

    if requested_mode is True or requested_mode == "full":
        return "full"
    if isinstance(requested_mode, str) and requested_mode in (
        "stride_7",
        "stride_4",
        "stride_3",
        "stride_2",
        "inv_stride_3",
    ):
        return requested_mode
    if requested_mode is False or requested_mode == "none":
        return "none"

    ram_gib = macos_total_ram_bytes() / float(1024 ** 3)
    headroom_gib = mps_usable_activation_headroom_gib()
    if batch_tokens > 9600:
        return "full"

    tok_scale = max(1.0, float(batch_tokens) / 4352.0)

    def _threshold_for(mode: str) -> float:
        base_map = {
            "none": 38.0,
            "stride_7": 27.5,
            "stride_4": 25.0,
            "stride_3": 23.0,
            "stride_2": 20.5,
            "inv_stride_3": 16.5,
        }
        # Fixed ~11.3 GiB base + cushion, variable activation portion scales with batch_tokens
        raw = base_map[mode]
        return 11.3 + (raw - 11.3) * tok_scale

    if (
        ram_gib >= 120.0
        and batch_tokens <= 4800
        and headroom_gib is None
    ):
        return "none"

    if ram_gib >= 60.0:
        if headroom_gib is None:
            return "stride_2"
        candidates = (
            ("none", "stride_7", "stride_4", "stride_3", "stride_2", "inv_stride_3")
            if (ram_gib >= 90.0 and batch_tokens <= 4800)
            else ("stride_7", "stride_4", "stride_3", "stride_2", "inv_stride_3")
        )
        for mode in candidates:
            thresh = _threshold_for(mode)
            if prev_mode == mode:
                thresh -= 1.5
            if headroom_gib >= thresh:
                return mode
    return "full"


def maybe_trim_mps_cache(slack_bytes: int = 24 * (1024 ** 3)) -> None:
    """Trim MPS caching-allocator pool only when genuine multi-bucket surplus exceeds working set.

    At the start of `forward()`, `driver - active` naturally holds the ~10-19 GiB activation
    working set freed by the preceding `backward()` ready for zero-cost reuse; trimming at a
    small threshold (e.g. 2 GiB) would unmap and re-fault ~17 GiB of IOGPU pages every step.
    Only trim when idle pool slack exceeds `slack_bytes` (default 24 GiB) or free system RAM
    drops below 5 GiB with >= 4 GiB of idle MPS pool slack.
    """
    if not torch.backends.mps.is_available():
        return
    try:
        driver = int(torch.mps.driver_allocated_memory())
        active = int(torch.mps.current_allocated_memory())
        slack = driver - active
        if slack >= slack_bytes:
            torch.mps.empty_cache()
            return
        if slack >= 4 * (1024 ** 3):
            sys_free = macos_available_ram_bytes()
            if sys_free is not None and sys_free < 8 * (1024 ** 3):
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
        mask_u8 = (
            valid_mask
            if (valid_mask.dtype == torch.uint8 and valid_mask.is_contiguous())
            else valid_mask.to(dtype=torch.uint8).contiguous()
        )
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


def _run_flash_gqa_bwd(
    grad_out: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    mask_buf: torch.Tensor,
    has_mask: bool,
    orig_len: int,
    padded_len: int,
    pad16: int,
    hk: int,
    hq: int,
):
    bsz = q_c.shape[0]
    do_c = (
        grad_out
        if (grad_out.dtype == torch.bfloat16 and grad_out.is_contiguous())
        else grad_out.to(dtype=torch.bfloat16).contiguous()
    )
    if pad16 > 0:
        do_c = F.pad(do_c, (0, 0, 0, 0, 0, pad16))

    delta = torch.empty((bsz, hq, padded_len), dtype=torch.float32, device=q_c.device)
    dq = torch.empty_like(q_c)
    dk = torch.empty_like(k_c)
    dv = torch.empty_like(v_c)

    num_tiles = padded_len // 16
    num_kv_groups = (padded_len + 63) // 64
    lib = _compiled_library(1 if has_mask else 0)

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
    if (padded_len % 32) == 0:
        lib.flash_gqa_bwd_dv_bq32(
            q_c,
            k_c,
            do_c,
            lse,
            mask_buf,
            dv,
            padded_len,
            hk,
            threads=(128 * num_kv_groups, hk, bsz),
            group_size=(128, 1, 1),
        )
        lib.flash_gqa_bwd_dk_bq32(
            q_c,
            k_c,
            v_c,
            do_c,
            lse,
            delta,
            mask_buf,
            dk,
            padded_len,
            hk,
            threads=(128 * num_kv_groups, hk, bsz),
            group_size=(128, 1, 1),
        )
    else:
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
        dq = dq[:, :orig_len]
        dk = dk[:, :orig_len]
        dv = dv[:, :orig_len]
    return dq, dk, dv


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

        dq, dk, dv = _run_flash_gqa_bwd(
            grad_out,
            q_c,
            k_c,
            v_c,
            out,
            lse,
            mask_buf,
            ctx.has_mask,
            ctx.orig_len,
            ctx.padded_len,
            ctx.pad16,
            ctx.hk,
            ctx.hq,
        )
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


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        sc = scale.contiguous()
        features = xc.shape[-1]
        num_rows = xc.numel() // features
        out = torch.empty_like(xc)
        rstd = torch.empty((num_rows,), dtype=torch.float32, device=xc.device)
        _compiled_library(0).rmsnorm_fwd_bf16(
            xc,
            sc,
            out,
            rstd,
            num_rows,
            features,
            float(eps),
            threads=(256 * num_rows, 1, 1),
            group_size=(256, 1, 1),
        )
        ctx.save_for_backward(xc, sc, rstd)
        ctx.num_rows = num_rows
        ctx.features = features
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        xc, sc, rstd = ctx.saved_tensors
        dy = grad_out.to(dtype=torch.bfloat16).contiguous()
        dx = torch.empty_like(xc)
        _compiled_library(0).rmsnorm_bwd_bf16(
            dy,
            xc,
            sc,
            rstd,
            dx,
            ctx.num_rows,
            ctx.features,
            threads=(256 * ctx.num_rows, 1, 1),
            group_size=(256, 1, 1),
        )
        return dx, None, None


def fused_rmsnorm_bf16(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """BF16 RMSNorm with FP32 internal variance reduction and zero x.float() allocation."""
    if not torch.is_grad_enabled() or not x.requires_grad:
        xc = x.contiguous()
        sc = scale.contiguous()
        features = xc.shape[-1]
        num_rows = xc.numel() // features
        out = torch.empty_like(xc)
        rstd = torch.empty((num_rows,), dtype=torch.float32, device=xc.device)
        _compiled_library(0).rmsnorm_fwd_bf16(
            xc,
            sc,
            out,
            rstd,
            num_rows,
            features,
            float(eps),
            threads=(256 * num_rows, 1, 1),
            group_size=(256, 1, 1),
        )
        return out
    return _FusedRMSNormFn.apply(x, scale, eps)


class _FusedRMSNormModFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        ns = norm_scale.contiguous()
        ms = mod_scale.contiguous()
        mb = mod_shift.contiguous()
        bsz, seq_len, features = xc.shape
        num_rows = bsz * seq_len
        out = torch.empty_like(xc)
        rstd = torch.empty((num_rows,), dtype=torch.float32, device=xc.device)
        _compiled_library(0).rmsnorm_mod_fwd_bf16(
            xc,
            ns,
            ms,
            mb,
            out,
            rstd,
            num_rows,
            seq_len,
            features,
            float(eps),
            threads=(256 * num_rows, 1, 1),
            group_size=(256, 1, 1),
        )
        ctx.save_for_backward(xc, ns, ms, rstd)
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        ctx.features = features
        ctx.num_rows = num_rows
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, ns, ms, rstd = ctx.saved_tensors
        dh = grad_out.to(dtype=torch.bfloat16).contiguous()
        lib = _compiled_library(0)

        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(xc)
            lib.rmsnorm_mod_bwd_dx_bf16(
                dh,
                xc,
                ns,
                ms,
                rstd,
                dx,
                ctx.num_rows,
                ctx.seq_len,
                ctx.features,
                threads=(256 * ctx.num_rows, 1, 1),
                group_size=(256, 1, 1),
            )
        else:
            dx = None

        need_ds = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]
        if need_ds or need_db:
            dms = torch.empty_like(ms)
            dmb = torch.empty_like(ms)
            grid_x = ((ctx.features + 31) // 32) * 32
            lib.rmsnorm_mod_bwd_dmod_bf16(
                dh,
                xc,
                ns,
                rstd,
                dms,
                dmb,
                ctx.seq_len,
                ctx.features,
                threads=(grid_x, 8, ctx.bsz),
                group_size=(32, 8, 1),
            )
        else:
            dms = None
            dmb = None

        return (
            dx,
            None,
            dms if need_ds else None,
            dmb if need_db else None,
            None,
        )


def fused_rmsnorm_mod_bf16(
    x: torch.Tensor,
    norm_scale: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused `(1 + mod_scale) * rmsnorm(x) + mod_shift` eliminating x.float() and norm_out saves."""
    if not torch.is_grad_enabled() or not (
        x.requires_grad or mod_scale.requires_grad or mod_shift.requires_grad
    ):
        xc = x.contiguous()
        ns = norm_scale.contiguous()
        ms = mod_scale.contiguous()
        mb = mod_shift.contiguous()
        bsz, seq_len, features = xc.shape
        num_rows = bsz * seq_len
        out = torch.empty_like(xc)
        rstd = torch.empty((num_rows,), dtype=torch.float32, device=xc.device)
        _compiled_library(0).rmsnorm_mod_fwd_bf16(
            xc,
            ns,
            ms,
            mb,
            out,
            rstd,
            num_rows,
            seq_len,
            features,
            float(eps),
            threads=(256 * num_rows, 1, 1),
            group_size=(256, 1, 1),
        )
        return out
    return _FusedRMSNormModFn.apply(x, norm_scale, mod_scale, mod_shift, eps)


class _PackedGateUpSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
        wd_u: Optional[torch.Tensor],
        wu_u: Optional[torch.Tensor],
        s_u: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = w_packed.shape[0] // 2
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype

        gu_2d = torch.mm(x_2d, w_packed.t())

        both_same_rank = (
            wd_g is not None
            and wd_u is not None
            and wd_g.shape[0] == wd_u.shape[0]
        )
        if both_same_rank:
            r = wd_g.shape[0]
            wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            wd_both = torch.cat((wd_g_dt, wd_u_dt), dim=0)
            lx_both = torch.mm(x_2d, wd_both.t())
            gu_2d[:, :mlp_dim].addmm_(lx_both[:, :r], wu_g_dt.t(), beta=1.0, alpha=s_g)
            gu_2d[:, mlp_dim:].addmm_(lx_both[:, r:], wu_u_dt.t(), beta=1.0, alpha=s_u)
            ctx.save_for_backward(xc, gu_2d, w_packed, lx_both, wd_both, wu_g_dt, wu_u_dt)
            ctx.mode = "both"
            ctx.r = r
            ctx.wd_g_dtype = wd_g.dtype
            ctx.wu_g_dtype = wu_g.dtype
            ctx.wd_u_dtype = wd_u.dtype
            ctx.wu_u_dtype = wu_u.dtype
        else:
            tensors = [xc, gu_2d, w_packed]
            ctx.has_g = wd_g is not None
            ctx.has_u = wd_u is not None
            if ctx.has_g:
                wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
                wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
                lx_g = torch.mm(x_2d, wd_g_dt.t())
                gu_2d[:, :mlp_dim].addmm_(lx_g, wu_g_dt.t(), beta=1.0, alpha=s_g)
                tensors.extend([lx_g, wd_g_dt, wu_g_dt])
                ctx.wd_g_dtype = wd_g.dtype
                ctx.wu_g_dtype = wu_g.dtype
            if ctx.has_u:
                wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
                wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
                lx_u = torch.mm(x_2d, wd_u_dt.t())
                gu_2d[:, mlp_dim:].addmm_(lx_u, wu_u_dt.t(), beta=1.0, alpha=s_u)
                tensors.extend([lx_u, wd_u_dt, wu_u_dt])
                ctx.wd_u_dtype = wd_u.dtype
                ctx.wu_u_dtype = wu_u.dtype
            ctx.save_for_backward(*tensors)
            ctx.mode = "partial"

        ctx.mlp_dim = mlp_dim
        ctx.s_g = s_g
        ctx.s_u = s_u

        out_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d,
            out_2d,
            n_elem,
            mlp_dim,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )
        return out_2d.reshape(*xc.shape[:-1], mlp_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        xc, gu_2d, w_packed = saved[0], saved[1], saved[2]
        dt = xc.dtype
        d_in = xc.shape[-1]
        mlp_dim = ctx.mlp_dim
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        n_elem = tot * mlp_dim

        dout_c = grad_out.to(dtype=dt).contiguous()
        dgu_2d = torch.empty_like(gu_2d)
        _compiled_library(0).swiglu_gu_bwd_bf16(
            dout_c,
            gu_2d,
            dgu_2d,
            n_elem,
            mlp_dim,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )

        need_dx = ctx.needs_input_grad[0]
        dx_2d = torch.mm(dgu_2d, w_packed) if need_dx else None
        dwd_g = dwu_g = dwd_u = dwu_u = None

        if ctx.mode == "both":
            lx_both, wd_both, wu_g_dt, wu_u_dt = saved[3], saved[4], saved[5], saved[6]
            r = ctx.r
            dg = dgu_2d[:, :mlp_dim]
            du = dgu_2d[:, mlp_dim:]
            dg_s = dg if ctx.s_g == 1.0 else (dg * ctx.s_g)
            du_s = du if ctx.s_u == 1.0 else (du * ctx.s_u)

            if ctx.needs_input_grad[3]:
                dwu_g = torch.mm(dg_s.t(), lx_both[:, :r]).to(dtype=ctx.wu_g_dtype)
            if ctx.needs_input_grad[6]:
                dwu_u = torch.mm(du_s.t(), lx_both[:, r:]).to(dtype=ctx.wu_u_dtype)

            need_dwd_g = ctx.needs_input_grad[2]
            need_dwd_u = ctx.needs_input_grad[5]
            if need_dx or need_dwd_g or need_dwd_u:
                glx_g = torch.mm(dg_s, wu_g_dt)
                glx_u = torch.mm(du_s, wu_u_dt)
                glx_both = torch.cat((glx_g, glx_u), dim=-1)
                if need_dwd_g or need_dwd_u:
                    dwd_both = torch.mm(glx_both.t(), x_2d)
                    if need_dwd_g:
                        dwd_g = dwd_both[:r].to(dtype=ctx.wd_g_dtype)
                    if need_dwd_u:
                        dwd_u = dwd_both[r:].to(dtype=ctx.wd_u_dtype)
                if dx_2d is not None:
                    dx_2d.addmm_(glx_both, wd_both)
        else:
            pos = 3
            if ctx.has_g:
                lx_g, wd_g_dt, wu_g_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                pos += 3
                dg = dgu_2d[:, :mlp_dim]
                dg_s = dg if ctx.s_g == 1.0 else (dg * ctx.s_g)
                if ctx.needs_input_grad[3]:
                    dwu_g = torch.mm(dg_s.t(), lx_g).to(dtype=ctx.wu_g_dtype)
                if need_dx or ctx.needs_input_grad[2]:
                    glx_g = torch.mm(dg_s, wu_g_dt)
                    if ctx.needs_input_grad[2]:
                        dwd_g = torch.mm(glx_g.t(), x_2d).to(dtype=ctx.wd_g_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_g, wd_g_dt)
            if ctx.has_u:
                lx_u, wd_u_dt, wu_u_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                du = dgu_2d[:, mlp_dim:]
                du_s = du if ctx.s_u == 1.0 else (du * ctx.s_u)
                if ctx.needs_input_grad[6]:
                    dwu_u = torch.mm(du_s.t(), lx_u).to(dtype=ctx.wu_u_dtype)
                if need_dx or ctx.needs_input_grad[5]:
                    glx_u = torch.mm(du_s, wu_u_dt)
                    if ctx.needs_input_grad[5]:
                        dwd_u = torch.mm(glx_u.t(), x_2d).to(dtype=ctx.wd_u_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_u, wd_u_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return dx, None, dwd_g, dwu_g, None, dwd_u, dwu_u, None


def fused_packed_swiglu_gu_bf16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    spec_gate,
    spec_up,
) -> torch.Tensor:
    """Packed `[gate | up]` base GEMM + in-place `addmm_` LoRA + strided SwiGLU."""
    wd_g, wu_g, s_g = spec_gate
    wd_u, wu_u, s_u = spec_up
    any_grad = (
        x.requires_grad
        or (wd_g is not None and (wd_g.requires_grad or wu_g.requires_grad))
        or (wd_u is not None and (wd_u.requires_grad or wu_u.requires_grad))
    )
    if not torch.is_grad_enabled() or not any_grad:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = w_packed.shape[0] // 2
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype
        gu_2d = torch.mm(x_2d, w_packed.t())
        if wd_g is not None:
            wd = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wu = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            gu_2d[:, :mlp_dim].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_g)
        if wd_u is not None:
            wd = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            gu_2d[:, mlp_dim:].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_u)
        out_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d, out_2d, n_elem, mlp_dim, threads=(n_elem, 1, 1), group_size=(256, 1, 1)
        )
        return out_2d.reshape(*xc.shape[:-1], mlp_dim)
    return _PackedGateUpSwiGLUFn.apply(x, w_packed, wd_g, wu_g, s_g, wd_u, wu_u, s_u)


def _run_packed_qkvg_attn_fwd_nograd(
    x: torch.Tensor,
    w_qkvg: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    freqs: torch.Tensor,
    valid_mask_u8: Optional[torch.Tensor],
    hq: int,
    hk: int,
    qk_eps: float,
    specs,
) -> torch.Tensor:
    xc = x.contiguous()
    bsz, seq_len, d_in = xc.shape
    tot = bsz * seq_len
    dt = xc.dtype
    x_2d = xc.reshape(tot, d_in)
    qkvg_2d = torch.mm(x_2d, w_qkvg.t())

    q_dim = hq * 128
    kv_dim = hk * 128
    spans = (
        (0, q_dim),
        (q_dim, q_dim + kv_dim),
        (q_dim + kv_dim, q_dim + 2 * kv_dim),
        (q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim),
    )
    for (start, end), (wd, wu, sc) in zip(spans, specs):
        if wd is not None:
            wd_dt = wd if wd.dtype == dt else wd.to(dtype=dt)
            wu_dt = wu if wu.dtype == dt else wu.to(dtype=dt)
            qkvg_2d[:, start:end].addmm_(torch.mm(x_2d, wd_dt.t()), wu_dt.t(), beta=1.0, alpha=sc)

    q_rot = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)
    k_rot = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
    v_out = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
    qk_rstd = torch.empty((tot, hq + hk), dtype=torch.float32, device=xc.device)
    lib0 = _compiled_library(0)
    lib0.qknorm_rope_from_qkvg_fwd(
        qkvg_2d,
        q_scale.contiguous(),
        k_scale.contiguous(),
        freqs.contiguous(),
        q_rot,
        k_rot,
        v_out,
        qk_rstd,
        tot,
        hq,
        hk,
        float(qk_eps),
        threads=(32, tot * (hq + 2 * hk), 1),
        group_size=(32, 4, 1),
    )
    _, _, _, attn_out, _, _, _, _, _, _, _, _ = _run_flash_gqa_fwd(
        q_rot, k_rot, v_out, valid_mask_u8
    )
    wo_in = torch.empty((bsz, seq_len, q_dim), dtype=dt, device=xc.device)
    n_elem = tot * q_dim
    stride = 2 * q_dim + 2 * kv_dim
    gate_off = q_dim + 2 * kv_dim
    lib0.attn_gate_from_qkvg_fwd(
        attn_out,
        qkvg_2d,
        wo_in,
        n_elem,
        q_dim,
        stride,
        gate_off,
        threads=(n_elem, 1, 1),
        group_size=(256, 1, 1),
    )
    return wo_in


class _PackedQKVGGatedAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkvg: torch.Tensor,
        q_scale: torch.Tensor,
        k_scale: torch.Tensor,
        freqs: torch.Tensor,
        valid_mask_u8: Optional[torch.Tensor],
        hq: int,
        hk: int,
        qk_eps: float,
        wd_q: Optional[torch.Tensor],
        wu_q: Optional[torch.Tensor],
        s_q: float,
        wd_k: Optional[torch.Tensor],
        wu_k: Optional[torch.Tensor],
        s_k: float,
        wd_v: Optional[torch.Tensor],
        wu_v: Optional[torch.Tensor],
        s_v: float,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        x_2d = xc.reshape(tot, d_in)
        qkvg_2d = torch.mm(x_2d, w_qkvg.t())

        q_dim = hq * 128
        kv_dim = hk * 128
        spans = (
            (0, q_dim),
            (q_dim, q_dim + kv_dim),
            (q_dim + kv_dim, q_dim + 2 * kv_dim),
            (q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim),
        )
        wds = (wd_q, wd_k, wd_v, wd_g)
        wus = (wu_q, wu_k, wu_v, wu_g)
        scs = (s_q, s_k, s_v, s_g)

        all_four_same_rank = (
            all(w is not None for w in wds)
            and len({w.shape[0] for w in wds}) == 1
        )
        if all_four_same_rank:
            r = wd_q.shape[0]
            wds_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wds]
            wus_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wus]
            wd_all = torch.cat(wds_dt, dim=0)
            lx_all = torch.mm(x_2d, wd_all.t())
            for i, ((start, end), wu_dt, sc) in enumerate(zip(spans, wus_dt, scs)):
                qkvg_2d[:, start:end].addmm_(
                    lx_all[:, i * r : (i + 1) * r], wu_dt.t(), beta=1.0, alpha=sc
                )
            lora_saved = [lx_all, wd_all, *wus_dt]
            ctx.lora_mode = "all4"
            ctx.r = r
        else:
            lora_saved = []
            active_flags = []
            for (start, end), wd, wu, sc in zip(spans, wds, wus, scs):
                if wd is not None:
                    wd_dt = wd if wd.dtype == dt else wd.to(dtype=dt)
                    wu_dt = wu if wu.dtype == dt else wu.to(dtype=dt)
                    lx = torch.mm(x_2d, wd_dt.t())
                    qkvg_2d[:, start:end].addmm_(lx, wu_dt.t(), beta=1.0, alpha=sc)
                    lora_saved.extend([lx, wd_dt, wu_dt])
                    active_flags.append(True)
                else:
                    active_flags.append(False)
            ctx.lora_mode = "partial"
            ctx.active_flags = tuple(active_flags)

        ctx.wd_dtypes = tuple(w.dtype if w is not None else None for w in wds)
        ctx.wu_dtypes = tuple(w.dtype if w is not None else None for w in wus)
        ctx.scs = scs
        ctx.spans = spans
        ctx.hq = hq
        ctx.hk = hk

        qs_c = q_scale.contiguous()
        ks_c = k_scale.contiguous()
        fc = freqs.contiguous()
        q_rot = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)
        k_rot = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        v_out = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        qk_rstd = torch.empty((tot, hq + hk), dtype=torch.float32, device=xc.device)

        lib0 = _compiled_library(0)
        lib0.qknorm_rope_from_qkvg_fwd(
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            q_rot,
            k_rot,
            v_out,
            qk_rstd,
            tot,
            hq,
            hk,
            float(qk_eps),
            threads=(32, tot * (hq + 2 * hk), 1),
            group_size=(32, 4, 1),
        )

        (
            q_c,
            k_c,
            v_c,
            attn_out,
            lse,
            mask_u8,
            orig_len,
            padded_len,
            pad16,
            _,
            _,
            has_mask,
        ) = _run_flash_gqa_fwd(q_rot, k_rot, v_out, valid_mask_u8)
        attn_valid = attn_out[:, :orig_len].contiguous() if pad16 > 0 else attn_out

        wo_in = torch.empty((bsz, seq_len, q_dim), dtype=dt, device=xc.device)
        n_elem = tot * q_dim
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        lib0.attn_gate_from_qkvg_fwd(
            attn_valid,
            qkvg_2d,
            wo_in,
            n_elem,
            q_dim,
            stride,
            gate_off,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )

        ctx.orig_len = orig_len
        ctx.padded_len = padded_len
        ctx.pad16 = pad16
        ctx.has_mask = has_mask
        base_saved = [
            xc,
            w_qkvg,
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            qk_rstd,
            q_c,
            k_c,
            v_c,
            attn_out,
            attn_valid,
            lse,
        ]
        if has_mask:
            base_saved.append(mask_u8)
        ctx.num_base_saved = len(base_saved)
        ctx.save_for_backward(*base_saved, *lora_saved)
        return wo_in

    @staticmethod
    def backward(ctx, grad_wo_in: torch.Tensor):
        saved = ctx.saved_tensors
        base_saved = saved[: ctx.num_base_saved]
        lora_saved = saved[ctx.num_base_saved :]

        if ctx.has_mask:
            (
                xc,
                w_qkvg,
                qkvg_2d,
                qs_c,
                ks_c,
                fc,
                qk_rstd,
                q_c,
                k_c,
                v_c,
                attn_out,
                attn_valid,
                lse,
                mask_u8,
            ) = base_saved
            mask_buf = mask_u8
        else:
            (
                xc,
                w_qkvg,
                qkvg_2d,
                qs_c,
                ks_c,
                fc,
                qk_rstd,
                q_c,
                k_c,
                v_c,
                attn_out,
                attn_valid,
                lse,
            ) = base_saved
            mask_buf = _dummy_mask()

        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        hq = ctx.hq
        hk = ctx.hk
        q_dim = hq * 128
        kv_dim = hk * 128
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        n_elem = tot * q_dim

        d_wo_c = grad_wo_in.to(dtype=dt).contiguous()
        d_qkvg_2d = torch.empty_like(qkvg_2d)
        d_attn_out = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)

        lib0 = _compiled_library(0)
        lib0.attn_gate_from_qkvg_bwd(
            d_wo_c,
            attn_valid,
            qkvg_2d,
            d_attn_out,
            d_qkvg_2d,
            n_elem,
            q_dim,
            stride,
            gate_off,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )

        dq_rot, dk_rot, dv_in = _run_flash_gqa_bwd(
            d_attn_out,
            q_c,
            k_c,
            v_c,
            attn_out,
            lse,
            mask_buf,
            ctx.has_mask,
            ctx.orig_len,
            ctx.padded_len,
            ctx.pad16,
            hk,
            hq,
        )

        lib0.qknorm_rope_to_qkvg_bwd(
            dq_rot.contiguous(),
            dk_rot.contiguous(),
            dv_in.contiguous(),
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            qk_rstd,
            d_qkvg_2d,
            tot,
            hq,
            hk,
            threads=(32, tot * (hq + 2 * hk), 1),
            group_size=(32, 4, 1),
        )

        need_dx = ctx.needs_input_grad[0]
        x_2d = xc.reshape(tot, d_in)
        dx_2d = torch.mm(d_qkvg_2d, w_qkvg) if need_dx else None

        # Input arg positions for (wd_i, wu_i, s_i): 9, 12, 15, 18
        dwds = [None, None, None, None]
        dwus = [None, None, None, None]

        if ctx.lora_mode == "all4":
            lx_all, wd_all = lora_saved[0], lora_saved[1]
            wus_dt = lora_saved[2:6]
            r = ctx.r
            need_any_dwd = any(ctx.needs_input_grad[9 + 3 * i] for i in range(4))
            glx_parts = []
            for i, ((start, end), wu_dt, sc) in enumerate(
                zip(ctx.spans, wus_dt, ctx.scs)
            ):
                d_slice = d_qkvg_2d[:, start:end]
                d_s = d_slice if sc == 1.0 else (d_slice * sc)
                if ctx.needs_input_grad[10 + 3 * i]:
                    dwus[i] = torch.mm(
                        d_s.t(), lx_all[:, i * r : (i + 1) * r]
                    ).to(dtype=ctx.wu_dtypes[i])
                if need_dx or need_any_dwd:
                    glx_parts.append(torch.mm(d_s, wu_dt))
            if need_dx or need_any_dwd:
                glx_all = torch.cat(glx_parts, dim=-1)
                if need_any_dwd:
                    dwd_all = torch.mm(glx_all.t(), x_2d)
                    for i in range(4):
                        if ctx.needs_input_grad[9 + 3 * i]:
                            dwds[i] = dwd_all[i * r : (i + 1) * r].to(
                                dtype=ctx.wd_dtypes[i]
                            )
                if dx_2d is not None:
                    dx_2d.addmm_(glx_all, wd_all)
        else:
            pos = 0
            for i, (active, (start, end), sc) in enumerate(
                zip(ctx.active_flags, ctx.spans, ctx.scs)
            ):
                if not active:
                    continue
                lx_i, wd_dt, wu_dt = (
                    lora_saved[pos],
                    lora_saved[pos + 1],
                    lora_saved[pos + 2],
                )
                pos += 3
                d_slice = d_qkvg_2d[:, start:end]
                d_s = d_slice if sc == 1.0 else (d_slice * sc)
                if ctx.needs_input_grad[10 + 3 * i]:
                    dwus[i] = torch.mm(d_s.t(), lx_i).to(dtype=ctx.wu_dtypes[i])
                if need_dx or ctx.needs_input_grad[9 + 3 * i]:
                    glx_i = torch.mm(d_s, wu_dt)
                    if ctx.needs_input_grad[9 + 3 * i]:
                        dwds[i] = torch.mm(glx_i.t(), x_2d).to(dtype=ctx.wd_dtypes[i])
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_i, wd_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return (
            dx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dwds[0],
            dwus[0],
            None,
            dwds[1],
            dwus[1],
            None,
            dwds[2],
            dwus[2],
            None,
            dwds[3],
            dwus[3],
            None,
        )


def fused_packed_qkvg_attn_bf16(
    x: torch.Tensor,
    w_qkvg: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    freqs: torch.Tensor,
    valid_mask_u8: Optional[torch.Tensor],
    hq: int,
    hk: int,
    qk_eps: float,
    spec_q,
    spec_k,
    spec_v,
    spec_g,
) -> torch.Tensor:
    """Packed `[wq | wk | wv | gate]` + in-place LoRA + QKNorm+RoPE + M5 MPP GQA + Gate."""
    specs = (spec_q, spec_k, spec_v, spec_g)
    any_grad = x.requires_grad or any(
        wd is not None and (wd.requires_grad or wu.requires_grad)
        for wd, wu, _ in specs
    )
    if not torch.is_grad_enabled() or not any_grad:
        return _run_packed_qkvg_attn_fwd_nograd(
            x,
            w_qkvg,
            q_scale,
            k_scale,
            freqs,
            valid_mask_u8,
            hq,
            hk,
            qk_eps,
            specs,
        )
    wd_q, wu_q, s_q = spec_q
    wd_k, wu_k, s_k = spec_k
    wd_v, wu_v, s_v = spec_v
    wd_g, wu_g, s_g = spec_g
    return _PackedQKVGGatedAttnFn.apply(
        x,
        w_qkvg,
        q_scale,
        k_scale,
        freqs,
        valid_mask_u8,
        hq,
        hk,
        qk_eps,
        wd_q,
        wu_q,
        s_q,
        wd_k,
        wu_k,
        s_k,
        wd_v,
        wu_v,
        s_v,
        wd_g,
        wu_g,
        s_g,
    )


class _PackedGateUpSwiGLUDownFn(torch.autograd.Function):
    """Fused `[gate | up]` + LoRA + SwiGLU + `down` + LoRA without saving `130 MiB/block` `down_in`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        w_down: torch.Tensor,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
        wd_u: Optional[torch.Tensor],
        wu_u: Optional[torch.Tensor],
        s_u: float,
        wd_d: Optional[torch.Tensor],
        wu_d: Optional[torch.Tensor],
        s_d: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = w_packed.shape[0] // 2
        d_out = w_down.shape[0]
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype

        gu_2d = torch.mm(x_2d, w_packed.t())
        both_same_rank = (
            wd_g is not None and wd_u is not None and wd_g.shape[0] == wd_u.shape[0]
        )

        saved_list = [xc, gu_2d, w_packed, w_down]
        if both_same_rank:
            r = wd_g.shape[0]
            wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            wd_both = torch.cat((wd_g_dt, wd_u_dt), dim=0)
            lx_both = torch.mm(x_2d, wd_both.t())
            gu_2d[:, :mlp_dim].addmm_(lx_both[:, :r], wu_g_dt.t(), beta=1.0, alpha=s_g)
            gu_2d[:, mlp_dim:].addmm_(lx_both[:, r:], wu_u_dt.t(), beta=1.0, alpha=s_u)
            saved_list.extend([lx_both, wd_both, wu_g_dt, wu_u_dt])
            ctx.mode = "both"
            ctx.r = r
            ctx.wd_g_dtype = wd_g.dtype
            ctx.wu_g_dtype = wu_g.dtype
            ctx.wd_u_dtype = wd_u.dtype
            ctx.wu_u_dtype = wu_u.dtype
        else:
            ctx.has_g = wd_g is not None
            ctx.has_u = wd_u is not None
            if ctx.has_g:
                wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
                wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
                lx_g = torch.mm(x_2d, wd_g_dt.t())
                gu_2d[:, :mlp_dim].addmm_(lx_g, wu_g_dt.t(), beta=1.0, alpha=s_g)
                saved_list.extend([lx_g, wd_g_dt, wu_g_dt])
                ctx.wd_g_dtype = wd_g.dtype
                ctx.wu_g_dtype = wu_g.dtype
            if ctx.has_u:
                wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
                wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
                lx_u = torch.mm(x_2d, wd_u_dt.t())
                gu_2d[:, mlp_dim:].addmm_(lx_u, wu_u_dt.t(), beta=1.0, alpha=s_u)
                saved_list.extend([lx_u, wd_u_dt, wu_u_dt])
                ctx.wd_u_dtype = wd_u.dtype
                ctx.wu_u_dtype = wu_u.dtype
            ctx.mode = "partial"

        mid_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d,
            mid_2d,
            n_elem,
            mlp_dim,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )

        out_2d = torch.mm(mid_2d, w_down.t())
        ctx.has_d = wd_d is not None
        if ctx.has_d:
            wd_d_dt = wd_d if wd_d.dtype == dt else wd_d.to(dtype=dt)
            wu_d_dt = wu_d if wu_d.dtype == dt else wu_d.to(dtype=dt)
            lx_d = torch.mm(mid_2d, wd_d_dt.t())
            out_2d.addmm_(lx_d, wu_d_dt.t(), beta=1.0, alpha=s_d)
            saved_list.extend([lx_d, wd_d_dt, wu_d_dt])
            ctx.wd_d_dtype = wd_d.dtype
            ctx.wu_d_dtype = wu_d.dtype
        del mid_2d

        ctx.mlp_dim = mlp_dim
        ctx.s_g = s_g
        ctx.s_u = s_u
        ctx.s_d = s_d
        ctx.save_for_backward(*saved_list)
        return out_2d.reshape(*xc.shape[:-1], d_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        xc, gu_2d, w_packed, w_down = saved[0], saved[1], saved[2], saved[3]
        dt = xc.dtype
        d_in = xc.shape[-1]
        mlp_dim = ctx.mlp_dim
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        n_elem = tot * mlp_dim

        dout_2d = grad_out.to(dtype=dt).contiguous().reshape(tot, -1)
        d_mid_2d = torch.mm(dout_2d, w_down)

        dwd_d = dwu_d = None
        glx_d = None
        need_dwd_d = ctx.has_d and ctx.needs_input_grad[9]
        if ctx.has_d:
            lx_d, wd_d_dt, wu_d_dt = saved[-3], saved[-2], saved[-1]
            if ctx.needs_input_grad[10]:
                dwu_d = torch.mm(dout_2d.t(), lx_d).to(dtype=ctx.wu_d_dtype)
                if ctx.s_d != 1.0:
                    dwu_d.mul_(ctx.s_d)
            wu_d_s = wu_d_dt if ctx.s_d == 1.0 else (wu_d_dt * ctx.s_d)
            glx_d = torch.mm(dout_2d, wu_d_s)
            d_mid_2d.addmm_(glx_d, wd_d_dt)

        dgu_2d = torch.empty_like(gu_2d)
        lib0 = _compiled_library(0)
        if need_dwd_d:
            mid_tmp = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
            lib0.swiglu_gu_bwd_act_bf16(
                d_mid_2d,
                gu_2d,
                dgu_2d,
                mid_tmp,
                n_elem,
                mlp_dim,
                threads=(n_elem, 1, 1),
                group_size=(256, 1, 1),
            )
            del d_mid_2d
            dwd_d = torch.mm(glx_d.t(), mid_tmp).to(dtype=ctx.wd_d_dtype)
            del mid_tmp
        else:
            lib0.swiglu_gu_bwd_bf16(
                d_mid_2d,
                gu_2d,
                dgu_2d,
                n_elem,
                mlp_dim,
                threads=(n_elem, 1, 1),
                group_size=(256, 1, 1),
            )
            del d_mid_2d

        need_dx = ctx.needs_input_grad[0]
        dx_2d = torch.mm(dgu_2d, w_packed) if need_dx else None
        dwd_g = dwu_g = dwd_u = dwu_u = None

        if ctx.mode == "both":
            lx_both, wd_both, wu_g_dt, wu_u_dt = saved[4], saved[5], saved[6], saved[7]
            r = ctx.r
            dg = dgu_2d[:, :mlp_dim]
            du = dgu_2d[:, mlp_dim:]

            if ctx.needs_input_grad[4]:
                dwu_g = torch.mm(dg.t(), lx_both[:, :r]).to(dtype=ctx.wu_g_dtype)
                if ctx.s_g != 1.0:
                    dwu_g.mul_(ctx.s_g)
            if ctx.needs_input_grad[7]:
                dwu_u = torch.mm(du.t(), lx_both[:, r:]).to(dtype=ctx.wu_u_dtype)
                if ctx.s_u != 1.0:
                    dwu_u.mul_(ctx.s_u)

            need_dwd_g = ctx.needs_input_grad[3]
            need_dwd_u = ctx.needs_input_grad[6]
            if need_dx or need_dwd_g or need_dwd_u:
                wu_g_s = wu_g_dt if ctx.s_g == 1.0 else (wu_g_dt * ctx.s_g)
                wu_u_s = wu_u_dt if ctx.s_u == 1.0 else (wu_u_dt * ctx.s_u)
                glx_g = torch.mm(dg, wu_g_s)
                glx_u = torch.mm(du, wu_u_s)
                glx_both = torch.cat((glx_g, glx_u), dim=-1)
                if need_dwd_g or need_dwd_u:
                    dwd_both = torch.mm(glx_both.t(), x_2d)
                    if need_dwd_g:
                        dwd_g = dwd_both[:r].to(dtype=ctx.wd_g_dtype)
                    if need_dwd_u:
                        dwd_u = dwd_both[r:].to(dtype=ctx.wd_u_dtype)
                if dx_2d is not None:
                    dx_2d.addmm_(glx_both, wd_both)
        else:
            pos = 4
            if ctx.has_g:
                lx_g, wd_g_dt, wu_g_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                pos += 3
                dg = dgu_2d[:, :mlp_dim]
                dg_s = dg if ctx.s_g == 1.0 else (dg * ctx.s_g)
                if ctx.needs_input_grad[4]:
                    dwu_g = torch.mm(dg_s.t(), lx_g).to(dtype=ctx.wu_g_dtype)
                if need_dx or ctx.needs_input_grad[3]:
                    glx_g = torch.mm(dg_s, wu_g_dt)
                    if ctx.needs_input_grad[3]:
                        dwd_g = torch.mm(glx_g.t(), x_2d).to(dtype=ctx.wd_g_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_g, wd_g_dt)
            if ctx.has_u:
                lx_u, wd_u_dt, wu_u_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                du = dgu_2d[:, mlp_dim:]
                du_s = du if ctx.s_u == 1.0 else (du * ctx.s_u)
                if ctx.needs_input_grad[7]:
                    dwu_u = torch.mm(du_s.t(), lx_u).to(dtype=ctx.wu_u_dtype)
                if need_dx or ctx.needs_input_grad[6]:
                    glx_u = torch.mm(du_s, wu_u_dt)
                    if ctx.needs_input_grad[6]:
                        dwd_u = torch.mm(glx_u.t(), x_2d).to(dtype=ctx.wd_u_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_u, wd_u_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return (
            dx,
            None,
            None,
            dwd_g,
            dwu_g,
            None,
            dwd_u,
            dwu_u,
            None,
            dwd_d,
            dwu_d,
            None,
        )


def fused_packed_swiglu_gu_down_bf16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_down: torch.Tensor,
    spec_gate,
    spec_up,
    spec_down,
) -> torch.Tensor:
    """Packed `[gate | up]` + LoRA + strided SwiGLU + `down` + LoRA (saves 0 `down_in` bytes)."""
    wd_g, wu_g, s_g = spec_gate
    wd_u, wu_u, s_u = spec_up
    wd_d, wu_d, s_d = spec_down
    any_grad = (
        x.requires_grad
        or (wd_g is not None and (wd_g.requires_grad or wu_g.requires_grad))
        or (wd_u is not None and (wd_u.requires_grad or wu_u.requires_grad))
        or (wd_d is not None and (wd_d.requires_grad or wu_d.requires_grad))
    )
    if not torch.is_grad_enabled() or not any_grad:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = w_packed.shape[0] // 2
        d_out = w_down.shape[0]
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype
        gu_2d = torch.mm(x_2d, w_packed.t())
        if wd_g is not None:
            wd = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wu = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            gu_2d[:, :mlp_dim].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_g)
        if wd_u is not None:
            wd = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            gu_2d[:, mlp_dim:].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_u)
        mid_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d, mid_2d, n_elem, mlp_dim, threads=(n_elem, 1, 1), group_size=(256, 1, 1)
        )
        out_2d = torch.mm(mid_2d, w_down.t())
        if wd_d is not None:
            wd = wd_d if wd_d.dtype == dt else wd_d.to(dtype=dt)
            wu = wu_d if wu_d.dtype == dt else wu_d.to(dtype=dt)
            out_2d.addmm_(torch.mm(mid_2d, wd.t()), wu.t(), beta=1.0, alpha=s_d)
        return out_2d.reshape(*xc.shape[:-1], d_out)
    return _PackedGateUpSwiGLUDownFn.apply(
        x, w_packed, w_down, wd_g, wu_g, s_g, wd_u, wu_u, s_u, wd_d, wu_d, s_d
    )


class _PackedQKVGGatedAttnWoFn(torch.autograd.Function):
    """Fused `[wq | wk | wv | gate]` + QKNorm+RoPE + GQA + Gate + `wo` without saving `48.8 MiB/block` `wo_in`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkvg: torch.Tensor,
        w_wo: torch.Tensor,
        q_scale: torch.Tensor,
        k_scale: torch.Tensor,
        freqs: torch.Tensor,
        valid_mask_u8: Optional[torch.Tensor],
        hq: int,
        hk: int,
        qk_eps: float,
        wd_q: Optional[torch.Tensor],
        wu_q: Optional[torch.Tensor],
        s_q: float,
        wd_k: Optional[torch.Tensor],
        wu_k: Optional[torch.Tensor],
        s_k: float,
        wd_v: Optional[torch.Tensor],
        wu_v: Optional[torch.Tensor],
        s_v: float,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
        wd_o: Optional[torch.Tensor],
        wu_o: Optional[torch.Tensor],
        s_o: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        x_2d = xc.reshape(tot, d_in)
        qkvg_2d = torch.mm(x_2d, w_qkvg.t())

        q_dim = hq * 128
        kv_dim = hk * 128
        d_out = w_wo.shape[0]
        spans = (
            (0, q_dim),
            (q_dim, q_dim + kv_dim),
            (q_dim + kv_dim, q_dim + 2 * kv_dim),
            (q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim),
        )
        wds = (wd_q, wd_k, wd_v, wd_g)
        wus = (wu_q, wu_k, wu_v, wu_g)
        scs = (s_q, s_k, s_v, s_g)

        all_four_same_rank = (
            all(w is not None for w in wds)
            and len({w.shape[0] for w in wds}) == 1
        )
        if all_four_same_rank:
            r = wd_q.shape[0]
            wds_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wds]
            wus_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wus]
            wd_all = torch.cat(wds_dt, dim=0)
            lx_all = torch.mm(x_2d, wd_all.t())
            for i, ((start, end), wu_dt, sc) in enumerate(zip(spans, wus_dt, scs)):
                qkvg_2d[:, start:end].addmm_(
                    lx_all[:, i * r : (i + 1) * r], wu_dt.t(), beta=1.0, alpha=sc
                )
            lora_saved = [lx_all, wd_all, *wus_dt]
            ctx.lora_mode = "all4"
            ctx.r = r
        else:
            lora_saved = []
            active_flags = []
            for (start, end), wd, wu, sc in zip(spans, wds, wus, scs):
                if wd is not None:
                    wd_dt = wd if wd.dtype == dt else wd.to(dtype=dt)
                    wu_dt = wu if wu.dtype == dt else wu.to(dtype=dt)
                    lx = torch.mm(x_2d, wd_dt.t())
                    qkvg_2d[:, start:end].addmm_(lx, wu_dt.t(), beta=1.0, alpha=sc)
                    lora_saved.extend([lx, wd_dt, wu_dt])
                    active_flags.append(True)
                else:
                    active_flags.append(False)
            ctx.lora_mode = "partial"
            ctx.active_flags = tuple(active_flags)

        ctx.wd_dtypes = tuple(w.dtype if w is not None else None for w in wds)
        ctx.wu_dtypes = tuple(w.dtype if w is not None else None for w in wus)
        ctx.scs = scs
        ctx.spans = spans
        ctx.hq = hq
        ctx.hk = hk
        ctx.s_o = s_o

        qs_c = q_scale.contiguous()
        ks_c = k_scale.contiguous()
        fc = freqs.contiguous()
        q_rot = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)
        k_rot = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        v_out = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        qk_rstd = torch.empty((tot, hq + hk), dtype=torch.float32, device=xc.device)

        lib0 = _compiled_library(0)
        lib0.qknorm_rope_from_qkvg_fwd(
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            q_rot,
            k_rot,
            v_out,
            qk_rstd,
            tot,
            hq,
            hk,
            float(qk_eps),
            threads=(32, tot * (hq + 2 * hk), 1),
            group_size=(32, 4, 1),
        )

        (
            q_c,
            k_c,
            v_c,
            attn_out,
            lse,
            mask_u8,
            orig_len,
            padded_len,
            pad16,
            _,
            _,
            has_mask,
        ) = _run_flash_gqa_fwd(q_rot, k_rot, v_out, valid_mask_u8)
        attn_valid = attn_out[:, :orig_len].contiguous() if pad16 > 0 else attn_out

        wo_in_2d = torch.empty((tot, q_dim), dtype=dt, device=xc.device)
        n_elem = tot * q_dim
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        lib0.attn_gate_from_qkvg_fwd(
            attn_valid,
            qkvg_2d,
            wo_in_2d,
            n_elem,
            q_dim,
            stride,
            gate_off,
            threads=(n_elem, 1, 1),
            group_size=(256, 1, 1),
        )

        out_2d = torch.mm(wo_in_2d, w_wo.t())
        ctx.has_o = wd_o is not None
        if ctx.has_o:
            wd_o_dt = wd_o if wd_o.dtype == dt else wd_o.to(dtype=dt)
            wu_o_dt = wu_o if wu_o.dtype == dt else wu_o.to(dtype=dt)
            lx_o = torch.mm(wo_in_2d, wd_o_dt.t())
            out_2d.addmm_(lx_o, wu_o_dt.t(), beta=1.0, alpha=s_o)
            lora_saved.extend([lx_o, wd_o_dt, wu_o_dt])
            ctx.wd_o_dtype = wd_o.dtype
            ctx.wu_o_dtype = wu_o.dtype
        del wo_in_2d

        ctx.orig_len = orig_len
        ctx.padded_len = padded_len
        ctx.pad16 = pad16
        ctx.has_mask = has_mask
        base_saved = [
            xc,
            w_qkvg,
            w_wo,
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            qk_rstd,
            q_c,
            k_c,
            v_c,
            attn_out,
            attn_valid,
            lse,
        ]
        if has_mask:
            base_saved.append(mask_u8)
        ctx.num_base_saved = len(base_saved)
        ctx.save_for_backward(*base_saved, *lora_saved)
        return out_2d.reshape(bsz, seq_len, d_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        base_saved = saved[: ctx.num_base_saved]
        lora_saved = saved[ctx.num_base_saved :]

        if ctx.has_mask:
            (
                xc,
                w_qkvg,
                w_wo,
                qkvg_2d,
                qs_c,
                ks_c,
                fc,
                qk_rstd,
                q_c,
                k_c,
                v_c,
                attn_out,
                attn_valid,
                lse,
                mask_u8,
            ) = base_saved
            mask_buf = mask_u8
        else:
            (
                xc,
                w_qkvg,
                w_wo,
                qkvg_2d,
                qs_c,
                ks_c,
                fc,
                qk_rstd,
                q_c,
                k_c,
                v_c,
                attn_out,
                attn_valid,
                lse,
            ) = base_saved
            mask_buf = _dummy_mask()

        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        hq = ctx.hq
        hk = ctx.hk
        q_dim = hq * 128
        kv_dim = hk * 128
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        n_elem = tot * q_dim

        dout_2d = grad_out.to(dtype=dt).contiguous().reshape(tot, -1)
        d_wo_in = torch.mm(dout_2d, w_wo)

        dwd_o = dwu_o = None
        glx_o = None
        need_dwd_o = ctx.has_o and ctx.needs_input_grad[22]
        if ctx.has_o:
            lx_o, wd_o_dt, wu_o_dt = lora_saved[-3], lora_saved[-2], lora_saved[-1]
            qkvg_lora_saved = lora_saved[:-3]
            if ctx.needs_input_grad[23]:
                dwu_o = torch.mm(dout_2d.t(), lx_o).to(dtype=ctx.wu_o_dtype)
                if ctx.s_o != 1.0:
                    dwu_o.mul_(ctx.s_o)
            wu_o_s = wu_o_dt if ctx.s_o == 1.0 else (wu_o_dt * ctx.s_o)
            glx_o = torch.mm(dout_2d, wu_o_s)
            d_wo_in.addmm_(glx_o, wd_o_dt)
        else:
            qkvg_lora_saved = lora_saved

        d_qkvg_2d = torch.empty_like(qkvg_2d)
        d_attn_out = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)

        lib0 = _compiled_library(0)
        if need_dwd_o:
            wo_tmp = torch.empty((tot, q_dim), dtype=dt, device=xc.device)
            lib0.attn_gate_from_qkvg_bwd_act(
                d_wo_in,
                attn_valid,
                qkvg_2d,
                d_attn_out,
                d_qkvg_2d,
                wo_tmp,
                n_elem,
                q_dim,
                stride,
                gate_off,
                threads=(n_elem, 1, 1),
                group_size=(256, 1, 1),
            )
            del d_wo_in
            dwd_o = torch.mm(glx_o.t(), wo_tmp).to(dtype=ctx.wd_o_dtype)
            del wo_tmp
        else:
            lib0.attn_gate_from_qkvg_bwd(
                d_wo_in,
                attn_valid,
                qkvg_2d,
                d_attn_out,
                d_qkvg_2d,
                n_elem,
                q_dim,
                stride,
                gate_off,
                threads=(n_elem, 1, 1),
                group_size=(256, 1, 1),
            )
            del d_wo_in

        dq_rot, dk_rot, dv_in = _run_flash_gqa_bwd(
            d_attn_out,
            q_c,
            k_c,
            v_c,
            attn_out,
            lse,
            mask_buf,
            ctx.has_mask,
            ctx.orig_len,
            ctx.padded_len,
            ctx.pad16,
            hk,
            hq,
        )

        lib0.qknorm_rope_to_qkvg_bwd(
            dq_rot.contiguous(),
            dk_rot.contiguous(),
            dv_in.contiguous(),
            qkvg_2d,
            qs_c,
            ks_c,
            fc,
            qk_rstd,
            d_qkvg_2d,
            tot,
            hq,
            hk,
            threads=(32, tot * (hq + 2 * hk), 1),
            group_size=(32, 4, 1),
        )

        need_dx = ctx.needs_input_grad[0]
        x_2d = xc.reshape(tot, d_in)
        dx_2d = torch.mm(d_qkvg_2d, w_qkvg) if need_dx else None

        # Input arg positions for (wd_i, wu_i, s_i): 10, 13, 16, 19
        dwds = [None, None, None, None]
        dwus = [None, None, None, None]

        if ctx.lora_mode == "all4":
            lx_all, wd_all = qkvg_lora_saved[0], qkvg_lora_saved[1]
            wus_dt = qkvg_lora_saved[2:6]
            r = ctx.r
            need_any_dwd = any(ctx.needs_input_grad[10 + 3 * i] for i in range(4))
            glx_parts = []
            for i, ((start, end), wu_dt, sc) in enumerate(
                zip(ctx.spans, wus_dt, ctx.scs)
            ):
                d_slice = d_qkvg_2d[:, start:end]
                if ctx.needs_input_grad[11 + 3 * i]:
                    dwus[i] = torch.mm(
                        d_slice.t(), lx_all[:, i * r : (i + 1) * r]
                    ).to(dtype=ctx.wu_dtypes[i])
                    if sc != 1.0:
                        dwus[i].mul_(sc)
                if need_dx or need_any_dwd:
                    wu_s = wu_dt if sc == 1.0 else (wu_dt * sc)
                    glx_parts.append(torch.mm(d_slice, wu_s))
            if need_dx or need_any_dwd:
                glx_all = torch.cat(glx_parts, dim=-1)
                if need_any_dwd:
                    dwd_all = torch.mm(glx_all.t(), x_2d)
                    for i in range(4):
                        if ctx.needs_input_grad[10 + 3 * i]:
                            dwds[i] = dwd_all[i * r : (i + 1) * r].to(
                                dtype=ctx.wd_dtypes[i]
                            )
                if dx_2d is not None:
                    dx_2d.addmm_(glx_all, wd_all)
        else:
            pos = 0
            for i, (active, (start, end), sc) in enumerate(
                zip(ctx.active_flags, ctx.spans, ctx.scs)
            ):
                if not active:
                    continue
                lx_i, wd_dt, wu_dt = (
                    qkvg_lora_saved[pos],
                    qkvg_lora_saved[pos + 1],
                    qkvg_lora_saved[pos + 2],
                )
                pos += 3
                d_slice = d_qkvg_2d[:, start:end]
                d_s = d_slice if sc == 1.0 else (d_slice * sc)
                if ctx.needs_input_grad[11 + 3 * i]:
                    dwus[i] = torch.mm(d_s.t(), lx_i).to(dtype=ctx.wu_dtypes[i])
                if need_dx or ctx.needs_input_grad[10 + 3 * i]:
                    glx_i = torch.mm(d_s, wu_dt)
                    if ctx.needs_input_grad[10 + 3 * i]:
                        dwds[i] = torch.mm(glx_i.t(), x_2d).to(dtype=ctx.wd_dtypes[i])
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_i, wd_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return (
            dx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dwds[0],
            dwus[0],
            None,
            dwds[1],
            dwus[1],
            None,
            dwds[2],
            dwus[2],
            None,
            dwds[3],
            dwus[3],
            None,
            dwd_o,
            dwu_o,
            None,
        )


def fused_packed_qkvg_attn_wo_bf16(
    x: torch.Tensor,
    w_qkvg: torch.Tensor,
    w_wo: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    freqs: torch.Tensor,
    valid_mask_u8: Optional[torch.Tensor],
    hq: int,
    hk: int,
    qk_eps: float,
    spec_q,
    spec_k,
    spec_v,
    spec_g,
    spec_wo,
) -> torch.Tensor:
    """Packed `[wq | wk | wv | gate]` + QKNorm+RoPE + GQA + Gate + `wo` (saves 0 `wo_in` bytes)."""
    specs = (spec_q, spec_k, spec_v, spec_g)
    wd_o, wu_o, s_o = spec_wo
    any_grad = (
        x.requires_grad
        or any(
            wd is not None and (wd.requires_grad or wu.requires_grad)
            for wd, wu, _ in specs
        )
        or (wd_o is not None and (wd_o.requires_grad or wu_o.requires_grad))
    )
    if not torch.is_grad_enabled() or not any_grad:
        wo_in = _run_packed_qkvg_attn_fwd_nograd(
            x,
            w_qkvg,
            q_scale,
            k_scale,
            freqs,
            valid_mask_u8,
            hq,
            hk,
            qk_eps,
            specs,
        )
        bsz, seq_len, q_dim = wo_in.shape
        dt = wo_in.dtype
        wo_2d = wo_in.reshape(bsz * seq_len, q_dim)
        out_2d = torch.mm(wo_2d, w_wo.t())
        if wd_o is not None:
            wd = wd_o if wd_o.dtype == dt else wd_o.to(dtype=dt)
            wu = wu_o if wu_o.dtype == dt else wu_o.to(dtype=dt)
            out_2d.addmm_(torch.mm(wo_2d, wd.t()), wu.t(), beta=1.0, alpha=s_o)
        return out_2d.reshape(bsz, seq_len, w_wo.shape[0])
    wd_q, wu_q, s_q = spec_q
    wd_k, wu_k, s_k = spec_k
    wd_v, wu_v, s_v = spec_v
    wd_g, wu_g, s_g = spec_g
    return _PackedQKVGGatedAttnWoFn.apply(
        x,
        w_qkvg,
        w_wo,
        q_scale,
        k_scale,
        freqs,
        valid_mask_u8,
        hq,
        hk,
        qk_eps,
        wd_q,
        wu_q,
        s_q,
        wd_k,
        wu_k,
        s_k,
        wd_v,
        wu_v,
        s_v,
        wd_g,
        wu_g,
        s_g,
        wd_o,
        wu_o,
        s_o,
    )


class _GatedResidualBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        branch: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        xc = x.contiguous()
        bc = branch.contiguous()
        gc = gate.contiguous()
        bsz, seq_len, features = xc.shape
        num_rows = bsz * seq_len
        col4 = (features + 3) // 4
        out = torch.empty_like(xc)
        _compiled_library(0).gated_residual_fwd_bf16(
            xc,
            bc,
            gc,
            out,
            num_rows,
            seq_len,
            features,
            threads=(col4, num_rows, 1),
            group_size=(64, 4, 1),
        )
        ctx.seq_len = seq_len
        ctx.features = features
        ctx.bsz = bsz
        need_dgate = gate.requires_grad
        ctx.has_branch = need_dgate
        if need_dgate:
            ctx.save_for_backward(gc, bc)
        else:
            ctx.save_for_backward(gc)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        gc = saved[0]
        dy = grad_out.to(dtype=torch.bfloat16).contiguous()
        bsz = ctx.bsz
        seq_len = ctx.seq_len
        features = ctx.features
        num_rows = bsz * seq_len
        col4 = (features + 3) // 4
        lib0 = _compiled_library(0)

        dx = dy if ctx.needs_input_grad[0] else None
        d_branch = None
        if ctx.needs_input_grad[1]:
            d_branch = torch.empty_like(dy)
            lib0.gated_residual_bwd_dbranch_bf16(
                dy,
                gc,
                d_branch,
                num_rows,
                seq_len,
                features,
                threads=(col4, num_rows, 1),
                group_size=(64, 4, 1),
            )
        d_gate = None
        if ctx.needs_input_grad[2]:
            bc = saved[1]
            d_gate = torch.empty((bsz, 1, features), dtype=torch.bfloat16, device=dy.device)
            gx = ((features + 31) // 32) * 32
            lib0.gated_residual_bwd_dgate_bf16(
                dy,
                bc,
                d_gate,
                seq_len,
                features,
                threads=(gx, 8, bsz),
                group_size=(32, 8, 1),
            )
        return dx, d_branch, d_gate


def fused_gated_residual_bf16(
    x: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fused `x + gate * branch` for `[B, L, D]` BF16 tensors with `[B, 1, D]` gate."""
    if not torch.is_grad_enabled() or not (
        x.requires_grad or branch.requires_grad or gate.requires_grad
    ):
        xc = x.contiguous()
        bc = branch.contiguous()
        gc = gate.contiguous()
        bsz, seq_len, features = xc.shape
        num_rows = bsz * seq_len
        col4 = (features + 3) // 4
        out = torch.empty_like(xc)
        _compiled_library(0).gated_residual_fwd_bf16(
            xc,
            bc,
            gc,
            out,
            num_rows,
            seq_len,
            features,
            threads=(col4, num_rows, 1),
            group_size=(64, 4, 1),
        )
        return out
    return _GatedResidualBF16Fn.apply(x, branch, gate)


_W8A16_SCRATCH_WT: Optional[torch.Tensor] = None
_W8A16_SCRATCH_DYS: Optional[torch.Tensor] = None
_W8A16_DUMMY_SCALE: Optional[torch.Tensor] = None


def _get_w8a16_scratch(wt_numel: int, dys_numel: int, device: torch.device):
    global _W8A16_SCRATCH_WT, _W8A16_SCRATCH_DYS, _W8A16_DUMMY_SCALE
    if _W8A16_SCRATCH_WT is None or _W8A16_SCRATCH_WT.device != device or _W8A16_SCRATCH_WT.numel() < wt_numel:
        _W8A16_SCRATCH_WT = torch.empty((wt_numel,), dtype=torch.int8, device=device)
    if _W8A16_SCRATCH_DYS is None or _W8A16_SCRATCH_DYS.device != device or _W8A16_SCRATCH_DYS.numel() < dys_numel:
        _W8A16_SCRATCH_DYS = torch.empty((dys_numel,), dtype=torch.bfloat16, device=device)
    if _W8A16_DUMMY_SCALE is None or _W8A16_DUMMY_SCALE.device != device:
        _W8A16_DUMMY_SCALE = torch.ones((1,), dtype=torch.float32, device=device)
    return _W8A16_SCRATCH_WT, _W8A16_SCRATCH_DYS, _W8A16_DUMMY_SCALE


def mps_quantize_rowwise_i8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 frozen base weight on GPU to `(w_i8 [N, K], sw_f32 [N])`."""
    wc = w_bf16.detach().to(dtype=torch.bfloat16).contiguous()
    n, k = wc.shape
    wq = torch.empty((n, k), dtype=torch.int8, device=wc.device)
    sw = torch.empty((n,), dtype=torch.float32, device=wc.device)
    _compiled_library(0).quant_bf16_to_i8_rowwise(
        wc, wq, sw, n, k, threads=(256 * n, 1, 1), group_size=(256, 1, 1)
    )
    return wq, sw


def mps_i8_mm_nt(
    x_2d: torch.Tensor,
    wq: torch.Tensor,
    sw: torch.Tensor,
    mode: str = "w8a8",
) -> torch.Tensor:
    """Compute `x_2d [M, K] @ (wq [N, K] * sw[:, None])^T -> [M, N]` BF16 via M5 MPP TensorOps."""
    xc = x_2d.contiguous()
    sw_f32 = sw if (sw.dtype == torch.float32 and sw.is_contiguous()) else sw.to(dtype=torch.float32).contiguous()
    m, k = xc.shape
    n = wq.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=xc.device)
    lib0 = _compiled_library(0)
    gx = ((n + 63) // 64) * 128
    gy = (m + 63) // 64
    if mode == "w8a16":
        lib0.gemm_bf16_x_i8_nt(
            xc, wq, sw_f32, out, m, n, k, 1, threads=(gx, gy, 1), group_size=(128, 1, 1)
        )
        return out
    xq = torch.empty((m, k), dtype=torch.int8, device=xc.device)
    sx = torch.empty((m,), dtype=torch.float32, device=xc.device)
    lib0.quant_bf16_to_i8_rowwise(
        xc, xq, sx, m, k, threads=(256 * m, 1, 1), group_size=(256, 1, 1)
    )
    lib0.gemm_i8_nt_bf16(
        xq, wq, sx, sw_f32, out, m, n, k, threads=(gx, gy, 1), group_size=(128, 1, 1)
    )
    return out


def mps_i8_mm_nn(
    dy_2d: torch.Tensor,
    wq: torch.Tensor,
    sw: torch.Tensor,
    mode: str = "w8a8",
) -> torch.Tensor:
    """Compute `dy_2d [M, N] @ (wq [N, K] * sw[:, None]) -> [M, K]` BF16 reusing the same `[N, K]` `wq`."""
    dyc = dy_2d.contiguous()
    sw_f32 = sw if (sw.dtype == torch.float32 and sw.is_contiguous()) else sw.to(dtype=torch.float32).contiguous()
    m, n = dyc.shape
    k = wq.shape[1]
    out = torch.empty((m, k), dtype=torch.bfloat16, device=dyc.device)
    lib0 = _compiled_library(0)
    gx = ((k + 63) // 64) * 128
    gy = (m + 63) // 64
    if mode == "w8a16":
        tot = m * n
        scratch_wt, scratch_dys, dummy_sc = _get_w8a16_scratch(k * n, tot, dyc.device)
        wt = scratch_wt[: k * n].reshape(k, n)
        dys = scratch_dys[:tot].reshape(m, n)
        lib0.transpose_i8_32x32(
            wq,
            wt,
            n,
            k,
            threads=(((k + 31) // 32) * 32, ((n + 31) // 32) * 8, 1),
            group_size=(32, 8, 1),
        )
        col4 = (n + 3) // 4
        lib0.scale_cols_bf16(
            dyc, sw_f32, dys, m, n, threads=(col4, m, 1), group_size=(64, 4, 1)
        )
        lib0.gemm_bf16_x_i8_nt(
            dys, wt, dummy_sc, out, m, k, n, 0, threads=(gx, gy, 1), group_size=(128, 1, 1)
        )
        return out
    dyq = torch.empty((m, n), dtype=torch.int8, device=dyc.device)
    sdy = torch.empty((m,), dtype=torch.float32, device=dyc.device)
    lib0.quant_bf16_colscaled_to_i8_rowwise(
        dyc, sw_f32, dyq, sdy, m, n, threads=(256 * m, 1, 1), group_size=(256, 1, 1)
    )
    lib0.gemm_i8_nn_bf16(
        dyq, wq, sdy, out, m, k, n, threads=(gx, gy, 1), group_size=(128, 1, 1)
    )
    return out


class _MPSPackedI8LinearFn(torch.autograd.Function):
    """Per-layer autograd fallback for packed INT8 base projections when fused block super-kernels decline."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        sw: torch.Tensor,
        quant_mode: str,
    ) -> torch.Tensor:
        ctx.save_for_backward(wq, sw)
        ctx.quant_mode = quant_mode
        ctx.x_shape = x.shape
        x_2d = x.contiguous().reshape(-1, x.shape[-1])
        y_2d = mps_i8_mm_nt(x_2d, wq, sw, mode=quant_mode)
        return y_2d.reshape(*x.shape[:-1], wq.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        wq, sw = ctx.saved_tensors
        go_2d = grad_out.contiguous().reshape(-1, wq.shape[0])
        dx_2d = mps_i8_mm_nn(go_2d, wq, sw, mode=ctx.quant_mode)
        return dx_2d.reshape(ctx.x_shape), None, None, None


def mps_packed_i8_linear(
    x: torch.Tensor,
    wq: torch.Tensor,
    sw: torch.Tensor,
    mode: str = "w8a16",
) -> torch.Tensor:
    qmode = mode if mode in ("w8a8", "w8a16") else "w8a16"
    if (
        x.device.type == "mps"
        and x.dtype == torch.bfloat16
        and wq.device.type == "mps"
        and mpp_flash_available()
    ):
        return _MPSPackedI8LinearFn.apply(x, wq, sw, qmode)
    w_deq = (
        wq.to(device=x.device, dtype=torch.float32)
        * sw.to(device=x.device, dtype=torch.float32).unsqueeze(1)
    ).to(dtype=x.dtype)
    return torch.nn.functional.linear(x, w_deq, None)


class _PackedGateUpSwiGLUDownI8Fn(torch.autograd.Function):
    """M5 MPP INT8 (`w8a8` 136+ TOPS or `w8a16` 94 TFLOPS) packed `[gate|up]` + SwiGLU + `down` + BF16/FP32 LoRA."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq_gu: torch.Tensor,
        sw_gu: torch.Tensor,
        wq_down: torch.Tensor,
        sw_down: torch.Tensor,
        quant_mode: str,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
        wd_u: Optional[torch.Tensor],
        wu_u: Optional[torch.Tensor],
        s_u: float,
        wd_d: Optional[torch.Tensor],
        wu_d: Optional[torch.Tensor],
        s_d: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = wq_gu.shape[0] // 2
        d_out = wq_down.shape[0]
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype

        gu_2d = mps_i8_mm_nt(x_2d, wq_gu, sw_gu, mode=quant_mode)
        has_g = wd_g is not None
        has_u = wd_u is not None
        has_d = wd_d is not None
        ctx.has_g = has_g
        ctx.has_u = has_u
        ctx.has_d = has_d
        ctx.mlp_dim = mlp_dim
        ctx.quant_mode = quant_mode

        saved_list = [xc, gu_2d, wq_gu, sw_gu, wq_down, sw_down]

        if has_g and has_u and wd_g.shape[0] == wd_u.shape[0]:
            r = wd_g.shape[0]
            wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            wd_both = torch.cat((wd_g_dt, wd_u_dt), dim=0)
            lx_both = torch.mm(x_2d, wd_both.t())
            gu_2d[:, :mlp_dim].addmm_(lx_both[:, :r], wu_g_dt.t(), beta=1.0, alpha=s_g)
            gu_2d[:, mlp_dim:].addmm_(lx_both[:, r:], wu_u_dt.t(), beta=1.0, alpha=s_u)
            saved_list.extend([lx_both, wd_both, wu_g_dt, wu_u_dt])
            ctx.mode = "both"
            ctx.r = r
        else:
            ctx.mode = "separate"
            if has_g:
                wd_g_dt = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
                wu_g_dt = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
                lx_g = torch.mm(x_2d, wd_g_dt.t())
                gu_2d[:, :mlp_dim].addmm_(lx_g, wu_g_dt.t(), beta=1.0, alpha=s_g)
                saved_list.extend([lx_g, wd_g_dt, wu_g_dt])
            if has_u:
                wd_u_dt = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
                wu_u_dt = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
                lx_u = torch.mm(x_2d, wd_u_dt.t())
                gu_2d[:, mlp_dim:].addmm_(lx_u, wu_u_dt.t(), beta=1.0, alpha=s_u)
                saved_list.extend([lx_u, wd_u_dt, wu_u_dt])

        mid_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d, mid_2d, n_elem, mlp_dim, threads=(n_elem, 1, 1), group_size=(256, 1, 1)
        )

        out_2d = mps_i8_mm_nt(mid_2d, wq_down, sw_down, mode=quant_mode)
        if has_d:
            wd_d_dt = wd_d if wd_d.dtype == dt else wd_d.to(dtype=dt)
            wu_d_dt = wu_d if wu_d.dtype == dt else wu_d.to(dtype=dt)
            lx_d = torch.mm(mid_2d, wd_d_dt.t())
            out_2d.addmm_(lx_d, wu_d_dt.t(), beta=1.0, alpha=s_d)
            saved_list.extend([lx_d, wd_d_dt, wu_d_dt])
        del mid_2d

        ctx.wd_g_dtype = wd_g.dtype if has_g else None
        ctx.wu_g_dtype = wu_g.dtype if has_g else None
        ctx.wd_u_dtype = wd_u.dtype if has_u else None
        ctx.wu_u_dtype = wu_u.dtype if has_u else None
        ctx.wd_d_dtype = wd_d.dtype if has_d else None
        ctx.wu_d_dtype = wu_d.dtype if has_d else None
        ctx.s_g = s_g
        ctx.s_u = s_u
        ctx.s_d = s_d
        ctx.save_for_backward(*saved_list)
        return out_2d.reshape(*xc.shape[:-1], d_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        xc, gu_2d, wq_gu, sw_gu, wq_down, sw_down = saved[:6]
        dt = xc.dtype
        d_in = xc.shape[-1]
        mlp_dim = ctx.mlp_dim
        qmode = ctx.quant_mode
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        n_elem = tot * mlp_dim

        dout_2d = grad_out.to(dtype=dt).contiguous().reshape(tot, -1)
        d_mid_2d = mps_i8_mm_nn(dout_2d, wq_down, sw_down, mode=qmode)

        dwd_d = dwu_d = None
        glx_d = None
        # Input arg indices: 0=x, 1..5=wq/sw/mode, 6=wd_g,7=wu_g,8=s_g, 9=wd_u,10=wu_u,11=s_u, 12=wd_d,13=wu_d,14=s_d
        need_dwd_d = ctx.has_d and ctx.needs_input_grad[12]
        if ctx.has_d:
            lx_d, wd_d_dt, wu_d_dt = saved[-3], saved[-2], saved[-1]
            if ctx.needs_input_grad[13]:
                dwu_d = torch.mm(dout_2d.t(), lx_d).to(dtype=ctx.wu_d_dtype)
                if ctx.s_d != 1.0:
                    dwu_d.mul_(ctx.s_d)
            wu_d_s = wu_d_dt if ctx.s_d == 1.0 else (wu_d_dt * ctx.s_d)
            glx_d = torch.mm(dout_2d, wu_d_s)
            d_mid_2d.addmm_(glx_d, wd_d_dt)

        dgu_2d = torch.empty_like(gu_2d)
        lib0 = _compiled_library(0)
        if need_dwd_d:
            mid_tmp = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
            lib0.swiglu_gu_bwd_act_bf16(
                d_mid_2d, gu_2d, dgu_2d, mid_tmp, n_elem, mlp_dim,
                threads=(n_elem, 1, 1), group_size=(256, 1, 1),
            )
            del d_mid_2d
            dwd_d = torch.mm(glx_d.t(), mid_tmp).to(dtype=ctx.wd_d_dtype)
            del mid_tmp
        else:
            lib0.swiglu_gu_bwd_bf16(
                d_mid_2d, gu_2d, dgu_2d, n_elem, mlp_dim,
                threads=(n_elem, 1, 1), group_size=(256, 1, 1),
            )
            del d_mid_2d

        need_dx = ctx.needs_input_grad[0]
        dx_2d = mps_i8_mm_nn(dgu_2d, wq_gu, sw_gu, mode=qmode) if need_dx else None
        dwd_g = dwu_g = dwd_u = dwu_u = None

        if ctx.mode == "both":
            lx_both, wd_both, wu_g_dt, wu_u_dt = saved[6], saved[7], saved[8], saved[9]
            r = ctx.r
            dg = dgu_2d[:, :mlp_dim]
            du = dgu_2d[:, mlp_dim:]
            if ctx.needs_input_grad[7]:
                dwu_g = torch.mm(dg.t(), lx_both[:, :r]).to(dtype=ctx.wu_g_dtype)
                if ctx.s_g != 1.0:
                    dwu_g.mul_(ctx.s_g)
            if ctx.needs_input_grad[10]:
                dwu_u = torch.mm(du.t(), lx_both[:, r:]).to(dtype=ctx.wu_u_dtype)
                if ctx.s_u != 1.0:
                    dwu_u.mul_(ctx.s_u)
            need_dwd_g = ctx.needs_input_grad[6]
            need_dwd_u = ctx.needs_input_grad[9]
            if need_dx or need_dwd_g or need_dwd_u:
                wu_g_s = wu_g_dt if ctx.s_g == 1.0 else (wu_g_dt * ctx.s_g)
                wu_u_s = wu_u_dt if ctx.s_u == 1.0 else (wu_u_dt * ctx.s_u)
                glx_both = torch.cat((torch.mm(dg, wu_g_s), torch.mm(du, wu_u_s)), dim=-1)
                if need_dwd_g or need_dwd_u:
                    dwd_both = torch.mm(glx_both.t(), x_2d)
                    if need_dwd_g:
                        dwd_g = dwd_both[:r].to(dtype=ctx.wd_g_dtype)
                    if need_dwd_u:
                        dwd_u = dwd_both[r:].to(dtype=ctx.wd_u_dtype)
                if dx_2d is not None:
                    dx_2d.addmm_(glx_both, wd_both)
        else:
            pos = 6
            if ctx.has_g:
                lx_g, wd_g_dt, wu_g_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                pos += 3
                dg = dgu_2d[:, :mlp_dim]
                if ctx.needs_input_grad[7]:
                    dwu_g = torch.mm(dg.t(), lx_g).to(dtype=ctx.wu_g_dtype)
                    if ctx.s_g != 1.0:
                        dwu_g.mul_(ctx.s_g)
                if need_dx or ctx.needs_input_grad[6]:
                    wu_g_s = wu_g_dt if ctx.s_g == 1.0 else (wu_g_dt * ctx.s_g)
                    glx_g = torch.mm(dg, wu_g_s)
                    if ctx.needs_input_grad[6]:
                        dwd_g = torch.mm(glx_g.t(), x_2d).to(dtype=ctx.wd_g_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_g, wd_g_dt)
            if ctx.has_u:
                lx_u, wd_u_dt, wu_u_dt = saved[pos], saved[pos + 1], saved[pos + 2]
                du = dgu_2d[:, mlp_dim:]
                if ctx.needs_input_grad[10]:
                    dwu_u = torch.mm(du.t(), lx_u).to(dtype=ctx.wu_u_dtype)
                    if ctx.s_u != 1.0:
                        dwu_u.mul_(ctx.s_u)
                if need_dx or ctx.needs_input_grad[9]:
                    wu_u_s = wu_u_dt if ctx.s_u == 1.0 else (wu_u_dt * ctx.s_u)
                    glx_u = torch.mm(du, wu_u_s)
                    if ctx.needs_input_grad[9]:
                        dwd_u = torch.mm(glx_u.t(), x_2d).to(dtype=ctx.wd_u_dtype)
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_u, wd_u_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return (
            dx,
            None,
            None,
            None,
            None,
            None,
            dwd_g,
            dwu_g,
            None,
            dwd_u,
            dwu_u,
            None,
            dwd_d,
            dwu_d,
            None,
        )


def fused_packed_swiglu_gu_down_i8(
    x: torch.Tensor,
    wq_gu: torch.Tensor,
    sw_gu: torch.Tensor,
    wq_down: torch.Tensor,
    sw_down: torch.Tensor,
    quant_mode: str,
    chain_gate,
    chain_up,
    chain_down,
) -> torch.Tensor:
    """Packed INT8 (`w8a8` or `w8a16`) `[gate | up]` + SwiGLU + `down` + LoRA (supports multi-LoRA eval)."""
    any_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or any(wd.requires_grad or wu.requires_grad for wd, wu, _ in (*chain_gate, *chain_up, *chain_down))
    )
    if not any_grad:
        xc = x.contiguous()
        d_in = xc.shape[-1]
        mlp_dim = wq_gu.shape[0] // 2
        d_out = wq_down.shape[0]
        x_2d = xc.reshape(-1, d_in)
        tot = x_2d.shape[0]
        dt = xc.dtype
        gu_2d = mps_i8_mm_nt(x_2d, wq_gu, sw_gu, mode=quant_mode)
        for wd_g, wu_g, s_g in chain_gate:
            wd = wd_g if wd_g.dtype == dt else wd_g.to(dtype=dt)
            wu = wu_g if wu_g.dtype == dt else wu_g.to(dtype=dt)
            gu_2d[:, :mlp_dim].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_g)
        for wd_u, wu_u, s_u in chain_up:
            wd = wd_u if wd_u.dtype == dt else wd_u.to(dtype=dt)
            wu = wu_u if wu_u.dtype == dt else wu_u.to(dtype=dt)
            gu_2d[:, mlp_dim:].addmm_(torch.mm(x_2d, wd.t()), wu.t(), beta=1.0, alpha=s_u)
        mid_2d = torch.empty((tot, mlp_dim), dtype=dt, device=xc.device)
        n_elem = tot * mlp_dim
        _compiled_library(0).swiglu_gu_fwd_bf16(
            gu_2d, mid_2d, n_elem, mlp_dim, threads=(n_elem, 1, 1), group_size=(256, 1, 1)
        )
        out_2d = mps_i8_mm_nt(mid_2d, wq_down, sw_down, mode=quant_mode)
        for wd_d, wu_d, s_d in chain_down:
            wd = wd_d if wd_d.dtype == dt else wd_d.to(dtype=dt)
            wu = wu_d if wu_d.dtype == dt else wu_d.to(dtype=dt)
            out_2d.addmm_(torch.mm(mid_2d, wd.t()), wu.t(), beta=1.0, alpha=s_d)
        return out_2d.reshape(*xc.shape[:-1], d_out)

    wd_g, wu_g, s_g = chain_gate[0] if len(chain_gate) == 1 else (None, None, 0.0)
    wd_u, wu_u, s_u = chain_up[0] if len(chain_up) == 1 else (None, None, 0.0)
    wd_d, wu_d, s_d = chain_down[0] if len(chain_down) == 1 else (None, None, 0.0)
    return _PackedGateUpSwiGLUDownI8Fn.apply(
        x, wq_gu, sw_gu, wq_down, sw_down, quant_mode,
        wd_g, wu_g, s_g, wd_u, wu_u, s_u, wd_d, wu_d, s_d,
    )


class _PackedQKVGGatedAttnWoI8Fn(torch.autograd.Function):
    """M5 MPP INT8 (`w8a8` 136+ TOPS or `w8a16` 94 TFLOPS) `[wq|wk|wv|gate]` + QKNorm+RoPE + GQA + Gate + `wo`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq_qkvg: torch.Tensor,
        sw_qkvg: torch.Tensor,
        wq_wo: torch.Tensor,
        sw_wo: torch.Tensor,
        quant_mode: str,
        q_scale: torch.Tensor,
        k_scale: torch.Tensor,
        freqs: torch.Tensor,
        valid_mask_u8: Optional[torch.Tensor],
        hq: int,
        hk: int,
        qk_eps: float,
        wd_q: Optional[torch.Tensor],
        wu_q: Optional[torch.Tensor],
        s_q: float,
        wd_k: Optional[torch.Tensor],
        wu_k: Optional[torch.Tensor],
        s_k: float,
        wd_v: Optional[torch.Tensor],
        wu_v: Optional[torch.Tensor],
        s_v: float,
        wd_g: Optional[torch.Tensor],
        wu_g: Optional[torch.Tensor],
        s_g: float,
        wd_o: Optional[torch.Tensor],
        wu_o: Optional[torch.Tensor],
        s_o: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        x_2d = xc.reshape(tot, d_in)
        qkvg_2d = mps_i8_mm_nt(x_2d, wq_qkvg, sw_qkvg, mode=quant_mode)

        q_dim = hq * 128
        kv_dim = hk * 128
        d_out = wq_wo.shape[0]
        spans = (
            (0, q_dim),
            (q_dim, q_dim + kv_dim),
            (q_dim + kv_dim, q_dim + 2 * kv_dim),
            (q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim),
        )
        wds = (wd_q, wd_k, wd_v, wd_g)
        wus = (wu_q, wu_k, wu_v, wu_g)
        scs = (s_q, s_k, s_v, s_g)

        all_four_same_rank = (
            all(w is not None for w in wds)
            and len({w.shape[0] for w in wds}) == 1
        )
        if all_four_same_rank:
            r = wd_q.shape[0]
            wds_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wds]
            wus_dt = [w if w.dtype == dt else w.to(dtype=dt) for w in wus]
            wd_all = torch.cat(wds_dt, dim=0)
            lx_all = torch.mm(x_2d, wd_all.t())
            for i, ((start, end), wu_dt, sc) in enumerate(zip(spans, wus_dt, scs)):
                qkvg_2d[:, start:end].addmm_(
                    lx_all[:, i * r : (i + 1) * r], wu_dt.t(), beta=1.0, alpha=sc
                )
            lora_saved = [lx_all, wd_all, *wus_dt]
            ctx.lora_mode = "all4"
            ctx.r = r
        else:
            lora_saved = []
            active_flags = []
            for (start, end), wd, wu, sc in zip(spans, wds, wus, scs):
                if wd is not None:
                    wd_dt = wd if wd.dtype == dt else wd.to(dtype=dt)
                    wu_dt = wu if wu.dtype == dt else wu.to(dtype=dt)
                    lx = torch.mm(x_2d, wd_dt.t())
                    qkvg_2d[:, start:end].addmm_(lx, wu_dt.t(), beta=1.0, alpha=sc)
                    lora_saved.extend([lx, wd_dt, wu_dt])
                    active_flags.append(True)
                else:
                    active_flags.append(False)
            ctx.lora_mode = "partial"
            ctx.active_flags = tuple(active_flags)

        ctx.wd_dtypes = tuple(w.dtype if w is not None else None for w in wds)
        ctx.wu_dtypes = tuple(w.dtype if w is not None else None for w in wus)
        ctx.scs = scs
        ctx.spans = spans
        ctx.hq = hq
        ctx.hk = hk
        ctx.s_o = s_o
        ctx.quant_mode = quant_mode

        qs_c = q_scale.contiguous()
        ks_c = k_scale.contiguous()
        fc = freqs.contiguous()
        q_rot = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)
        k_rot = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        v_out = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        qk_rstd = torch.empty((tot, hq + hk), dtype=torch.float32, device=xc.device)

        lib0 = _compiled_library(0)
        lib0.qknorm_rope_from_qkvg_fwd(
            qkvg_2d, qs_c, ks_c, fc, q_rot, k_rot, v_out, qk_rstd,
            tot, hq, hk, float(qk_eps),
            threads=(32, tot * (hq + 2 * hk), 1), group_size=(32, 4, 1),
        )

        (
            q_c, k_c, v_c, attn_out, lse, mask_u8, orig_len, padded_len, pad16, _, _, has_mask,
        ) = _run_flash_gqa_fwd(q_rot, k_rot, v_out, valid_mask_u8)
        attn_valid = attn_out[:, :orig_len].contiguous() if pad16 > 0 else attn_out

        wo_in_2d = torch.empty((tot, q_dim), dtype=dt, device=xc.device)
        n_elem = tot * q_dim
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        lib0.attn_gate_from_qkvg_fwd(
            attn_valid, qkvg_2d, wo_in_2d, n_elem, q_dim, stride, gate_off,
            threads=(n_elem, 1, 1), group_size=(256, 1, 1),
        )

        out_2d = mps_i8_mm_nt(wo_in_2d, wq_wo, sw_wo, mode=quant_mode)
        ctx.has_o = wd_o is not None
        if ctx.has_o:
            wd_o_dt = wd_o if wd_o.dtype == dt else wd_o.to(dtype=dt)
            wu_o_dt = wu_o if wu_o.dtype == dt else wu_o.to(dtype=dt)
            lx_o = torch.mm(wo_in_2d, wd_o_dt.t())
            out_2d.addmm_(lx_o, wu_o_dt.t(), beta=1.0, alpha=s_o)
            lora_saved.extend([lx_o, wd_o_dt, wu_o_dt])
            ctx.wd_o_dtype = wd_o.dtype
            ctx.wu_o_dtype = wu_o.dtype
        del wo_in_2d

        ctx.orig_len = orig_len
        ctx.padded_len = padded_len
        ctx.pad16 = pad16
        ctx.has_mask = has_mask
        base_saved = [
            xc, wq_qkvg, sw_qkvg, wq_wo, sw_wo, qkvg_2d, qs_c, ks_c, fc, qk_rstd,
            q_c, k_c, v_c, attn_out, attn_valid, lse,
        ]
        if has_mask:
            base_saved.append(mask_u8)
        ctx.num_base_saved = len(base_saved)
        ctx.save_for_backward(*base_saved, *lora_saved)
        return out_2d.reshape(bsz, seq_len, d_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        base_saved = saved[: ctx.num_base_saved]
        lora_saved = saved[ctx.num_base_saved :]

        if ctx.has_mask:
            (
                xc, wq_qkvg, sw_qkvg, wq_wo, sw_wo, qkvg_2d, qs_c, ks_c, fc, qk_rstd,
                q_c, k_c, v_c, attn_out, attn_valid, lse, mask_u8,
            ) = base_saved
            mask_buf = mask_u8
        else:
            (
                xc, wq_qkvg, sw_qkvg, wq_wo, sw_wo, qkvg_2d, qs_c, ks_c, fc, qk_rstd,
                q_c, k_c, v_c, attn_out, attn_valid, lse,
            ) = base_saved
            mask_buf = _dummy_mask()

        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        hq = ctx.hq
        hk = ctx.hk
        qmode = ctx.quant_mode
        q_dim = hq * 128
        kv_dim = hk * 128
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        n_elem = tot * q_dim

        dout_2d = grad_out.to(dtype=dt).contiguous().reshape(tot, -1)
        d_wo_in = mps_i8_mm_nn(dout_2d, wq_wo, sw_wo, mode=qmode)

        # Input arg offsets: 0=x, 1..12=12 fixed args, (wd_i, wu_i, s_i) start at 13, 16, 19, 22, and wo at 25, 26, 27
        dwd_o = dwu_o = None
        glx_o = None
        need_dwd_o = ctx.has_o and ctx.needs_input_grad[25]
        if ctx.has_o:
            lx_o, wd_o_dt, wu_o_dt = lora_saved[-3], lora_saved[-2], lora_saved[-1]
            qkvg_lora_saved = lora_saved[:-3]
            if ctx.needs_input_grad[26]:
                dwu_o = torch.mm(dout_2d.t(), lx_o).to(dtype=ctx.wu_o_dtype)
                if ctx.s_o != 1.0:
                    dwu_o.mul_(ctx.s_o)
            wu_o_s = wu_o_dt if ctx.s_o == 1.0 else (wu_o_dt * ctx.s_o)
            glx_o = torch.mm(dout_2d, wu_o_s)
            d_wo_in.addmm_(glx_o, wd_o_dt)
        else:
            qkvg_lora_saved = lora_saved

        d_qkvg_2d = torch.empty_like(qkvg_2d)
        d_attn_out = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)

        lib0 = _compiled_library(0)
        if need_dwd_o:
            wo_tmp = torch.empty((tot, q_dim), dtype=dt, device=xc.device)
            lib0.attn_gate_from_qkvg_bwd_act(
                d_wo_in, attn_valid, qkvg_2d, d_attn_out, d_qkvg_2d, wo_tmp,
                n_elem, q_dim, stride, gate_off,
                threads=(n_elem, 1, 1), group_size=(256, 1, 1),
            )
            del d_wo_in
            dwd_o = torch.mm(glx_o.t(), wo_tmp).to(dtype=ctx.wd_o_dtype)
            del wo_tmp
        else:
            lib0.attn_gate_from_qkvg_bwd(
                d_wo_in, attn_valid, qkvg_2d, d_attn_out, d_qkvg_2d,
                n_elem, q_dim, stride, gate_off,
                threads=(n_elem, 1, 1), group_size=(256, 1, 1),
            )
            del d_wo_in

        dq_rot, dk_rot, dv_in = _run_flash_gqa_bwd(
            d_attn_out, q_c, k_c, v_c, attn_out, lse, mask_buf,
            ctx.has_mask, ctx.orig_len, ctx.padded_len, ctx.pad16, hk, hq,
        )

        lib0.qknorm_rope_to_qkvg_bwd(
            dq_rot.contiguous(), dk_rot.contiguous(), dv_in.contiguous(),
            qkvg_2d, qs_c, ks_c, fc, qk_rstd, d_qkvg_2d, tot, hq, hk,
            threads=(32, tot * (hq + 2 * hk), 1), group_size=(32, 4, 1),
        )

        need_dx = ctx.needs_input_grad[0]
        x_2d = xc.reshape(tot, d_in)
        dx_2d = mps_i8_mm_nn(d_qkvg_2d, wq_qkvg, sw_qkvg, mode=qmode) if need_dx else None

        dwds = [None, None, None, None]
        dwus = [None, None, None, None]

        if ctx.lora_mode == "all4":
            lx_all, wd_all = qkvg_lora_saved[0], qkvg_lora_saved[1]
            wus_dt = qkvg_lora_saved[2:6]
            r = ctx.r
            need_any_dwd = any(ctx.needs_input_grad[13 + 3 * i] for i in range(4))
            glx_parts = []
            for i, ((start, end), wu_dt, sc) in enumerate(
                zip(ctx.spans, wus_dt, ctx.scs)
            ):
                d_slice = d_qkvg_2d[:, start:end]
                if ctx.needs_input_grad[14 + 3 * i]:
                    dwus[i] = torch.mm(
                        d_slice.t(), lx_all[:, i * r : (i + 1) * r]
                    ).to(dtype=ctx.wu_dtypes[i])
                    if sc != 1.0:
                        dwus[i].mul_(sc)
                if need_dx or need_any_dwd:
                    wu_s = wu_dt if sc == 1.0 else (wu_dt * sc)
                    glx_parts.append(torch.mm(d_slice, wu_s))
            if need_dx or need_any_dwd:
                glx_all = torch.cat(glx_parts, dim=-1)
                if need_any_dwd:
                    dwd_all = torch.mm(glx_all.t(), x_2d)
                    for i in range(4):
                        if ctx.needs_input_grad[13 + 3 * i]:
                            dwds[i] = dwd_all[i * r : (i + 1) * r].to(
                                dtype=ctx.wd_dtypes[i]
                            )
                if dx_2d is not None:
                    dx_2d.addmm_(glx_all, wd_all)
        else:
            pos = 0
            for i, (active, (start, end), sc) in enumerate(
                zip(ctx.active_flags, ctx.spans, ctx.scs)
            ):
                if not active:
                    continue
                lx_i, wd_dt, wu_dt = (
                    qkvg_lora_saved[pos],
                    qkvg_lora_saved[pos + 1],
                    qkvg_lora_saved[pos + 2],
                )
                pos += 3
                d_slice = d_qkvg_2d[:, start:end]
                if ctx.needs_input_grad[14 + 3 * i]:
                    dwus[i] = torch.mm(d_slice.t(), lx_i).to(dtype=ctx.wu_dtypes[i])
                    if sc != 1.0:
                        dwus[i].mul_(sc)
                if need_dx or ctx.needs_input_grad[13 + 3 * i]:
                    wu_s = wu_dt if sc == 1.0 else (wu_dt * sc)
                    glx_i = torch.mm(d_slice, wu_s)
                    if ctx.needs_input_grad[13 + 3 * i]:
                        dwds[i] = torch.mm(glx_i.t(), x_2d).to(dtype=ctx.wd_dtypes[i])
                    if dx_2d is not None:
                        dx_2d.addmm_(glx_i, wd_dt)

        dx = dx_2d.reshape(xc.shape) if dx_2d is not None else None
        return (
            dx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dwds[0],
            dwus[0],
            None,
            dwds[1],
            dwus[1],
            None,
            dwds[2],
            dwus[2],
            None,
            dwds[3],
            dwus[3],
            None,
            dwd_o,
            dwu_o,
            None,
        )


def fused_packed_qkvg_attn_wo_i8(
    x: torch.Tensor,
    wq_qkvg: torch.Tensor,
    sw_qkvg: torch.Tensor,
    wq_wo: torch.Tensor,
    sw_wo: torch.Tensor,
    quant_mode: str,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    freqs: torch.Tensor,
    valid_mask_u8: Optional[torch.Tensor],
    hq: int,
    hk: int,
    qk_eps: float,
    chain_q,
    chain_k,
    chain_v,
    chain_g,
    chain_wo,
) -> torch.Tensor:
    """Packed INT8 (`w8a8` or `w8a16`) `[wq|wk|wv|gate]` + QKNorm+RoPE + GQA + Gate + `wo` (multi-LoRA eval)."""
    all_chains = (chain_q, chain_k, chain_v, chain_g)
    any_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or any(
            wd.requires_grad or wu.requires_grad
            for ch in (*all_chains, chain_wo)
            for wd, wu, _ in ch
        )
    )
    if not any_grad:
        xc = x.contiguous()
        bsz, seq_len, d_in = xc.shape
        tot = bsz * seq_len
        dt = xc.dtype
        x_2d = xc.reshape(tot, d_in)
        qkvg_2d = mps_i8_mm_nt(x_2d, wq_qkvg, sw_qkvg, mode=quant_mode)
        q_dim = hq * 128
        kv_dim = hk * 128
        spans = (
            (0, q_dim),
            (q_dim, q_dim + kv_dim),
            (q_dim + kv_dim, q_dim + 2 * kv_dim),
            (q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim),
        )
        for (start, end), ch in zip(spans, all_chains):
            for wd, wu, sc in ch:
                wd_dt = wd if wd.dtype == dt else wd.to(dtype=dt)
                wu_dt = wu if wu.dtype == dt else wu.to(dtype=dt)
                qkvg_2d[:, start:end].addmm_(torch.mm(x_2d, wd_dt.t()), wu_dt.t(), beta=1.0, alpha=sc)

        q_rot = torch.empty((bsz, seq_len, hq, 128), dtype=dt, device=xc.device)
        k_rot = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        v_out = torch.empty((bsz, seq_len, hk, 128), dtype=dt, device=xc.device)
        qk_rstd = torch.empty((tot, hq + hk), dtype=torch.float32, device=xc.device)
        lib0 = _compiled_library(0)
        lib0.qknorm_rope_from_qkvg_fwd(
            qkvg_2d, q_scale.contiguous(), k_scale.contiguous(), freqs.contiguous(),
            q_rot, k_rot, v_out, qk_rstd, tot, hq, hk, float(qk_eps),
            threads=(32, tot * (hq + 2 * hk), 1), group_size=(32, 4, 1),
        )
        _, _, _, attn_out, _, _, orig_len, _, pad16, _, _, _ = _run_flash_gqa_fwd(
            q_rot, k_rot, v_out, valid_mask_u8
        )
        attn_valid = attn_out[:, :orig_len].contiguous() if pad16 > 0 else attn_out
        wo_in_2d = torch.empty((tot, q_dim), dtype=dt, device=xc.device)
        n_elem = tot * q_dim
        stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        lib0.attn_gate_from_qkvg_fwd(
            attn_valid, qkvg_2d, wo_in_2d, n_elem, q_dim, stride, gate_off,
            threads=(n_elem, 1, 1), group_size=(256, 1, 1),
        )
        out_2d = mps_i8_mm_nt(wo_in_2d, wq_wo, sw_wo, mode=quant_mode)
        for wd_o, wu_o, s_o in chain_wo:
            wd = wd_o if wd_o.dtype == dt else wd_o.to(dtype=dt)
            wu = wu_o if wu_o.dtype == dt else wu_o.to(dtype=dt)
            out_2d.addmm_(torch.mm(wo_in_2d, wd.t()), wu.t(), beta=1.0, alpha=s_o)
        return out_2d.reshape(bsz, seq_len, wq_wo.shape[0])

    wd_q, wu_q, s_q = chain_q[0] if len(chain_q) == 1 else (None, None, 0.0)
    wd_k, wu_k, s_k = chain_k[0] if len(chain_k) == 1 else (None, None, 0.0)
    wd_v, wu_v, s_v = chain_v[0] if len(chain_v) == 1 else (None, None, 0.0)
    wd_g, wu_g, s_g = chain_g[0] if len(chain_g) == 1 else (None, None, 0.0)
    wd_o, wu_o, s_o = chain_wo[0] if len(chain_wo) == 1 else (None, None, 0.0)
    return _PackedQKVGGatedAttnWoI8Fn.apply(
        x, wq_qkvg, sw_qkvg, wq_wo, sw_wo, quant_mode,
        q_scale, k_scale, freqs, valid_mask_u8, hq, hk, qk_eps,
        wd_q, wu_q, s_q, wd_k, wu_k, s_k, wd_v, wu_v, s_v, wd_g, wu_g, s_g, wd_o, wu_o, s_o,
    )
