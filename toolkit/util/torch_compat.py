"""Compatibility shims for PyTorch 2.16+, where deprecated public TorchScript
entry points (`torch.jit.script`, `interface`, `trace`, `load`, `save`, etc.)
were removed from `torch.jit.__init__` while third-party dependencies (such as
`controlnet_aux`, older `timm`, and `kornia`) still reference them at import
time.
"""

import torch

_patched = False


def _eager_jit_decorator(obj=None, *args, **kwargs):
    if obj is None:
        def _wrap(fn):
            return fn
        return _wrap
    return obj


def apply_torch_compat_patches() -> None:
    global _patched
    if _patched:
        return
    _patched = True

    jit = getattr(torch, "jit", None)
    if jit is None:
        return

    # Eager passthrough decorators (matches PYTORCH_JIT=0 behavior without
    # AST-compiling unused third-party helpers or emitting FutureWarnings).
    for attr in ("script", "script_method", "interface"):
        if not hasattr(jit, attr):
            setattr(jit, attr, _eager_jit_decorator)

    # Re-export underlying C++/internal implementations that moved out of
    # `torch.jit.__init__` in PyTorch 2.16.
    _submodules = (
        ("torch.jit._trace", ("trace", "trace_module")),
        ("torch.jit._serialization", ("load", "save")),
        ("torch.jit._freeze", ("freeze", "optimize_for_inference")),
    )
    for mod_name, names in _submodules:
        missing = [n for n in names if not hasattr(jit, n)]
        if not missing:
            continue
        try:
            mod = __import__(mod_name, fromlist=missing)
        except Exception:
            continue
        for name in missing:
            fn = getattr(mod, name, None)
            if fn is not None:
                setattr(jit, name, fn)
