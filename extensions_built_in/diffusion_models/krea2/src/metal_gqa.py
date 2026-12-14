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
        pages = (
            int(stats.free_count)
            + int(stats.speculative_count)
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

    # requested_mode in ("auto", None) or unrecognized string.
    # Keep 96 GB Macs strictly on 'stride_2' (never 'none') under 'auto' so total MPS driver
    # memory stays ~38-44 GB (~50+ GB physical RAM free, zero swap pressure on boot SSD).
    # Reserve 'none' under 'auto' strictly for >=128 GB Macs with >=52 GiB headroom.
    ram_gib = macos_total_ram_bytes() / float(1024 ** 3)
    headroom_gib = mps_usable_activation_headroom_gib()

    if (
        ram_gib >= 120.0
        and batch_tokens <= 4800
        and (headroom_gib is None or headroom_gib >= 52.0)
    ):
        return "none"
    if (
        ram_gib >= 60.0
        and batch_tokens <= 9600
        and (headroom_gib is None or headroom_gib >= 26.0)
    ):
        return "stride_2"
    return "full"


def maybe_trim_mps_cache(slack_bytes: int = 2 * (1024 ** 3)) -> None:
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
