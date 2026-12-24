"""2D/3D dense inference. No in-place updates, implicit casts or layout copies."""
import torch
import torch_npu


def validate(x, r, w):
    if x.ndim not in (2, 3) or r.shape != x.shape or w.shape != x.shape[-1:] or x.numel() == 0:
        raise ValueError("Expected nonempty (..., H), (..., H), (H,)")
    if x.dtype not in (torch.bfloat16, torch.float16) or r.dtype != x.dtype or w.dtype != x.dtype:
        raise TypeError("Expected all BF16 or all FP16")
    if x.device.type != "npu" or r.device != x.device or w.device != x.device:
        raise ValueError("Inputs must be on the same NPU")
    if not (x.is_contiguous() and r.is_contiguous() and w.is_contiguous()):
        raise ValueError("Make tensors contiguous before timing")


def split_kernel(x, residual, weight, eps):
    z = x + residual
    y, _ = torch_npu.npu_rms_norm(z, weight, eps)
    return y, z


def fused_kernel(x, residual, weight, eps):
    y, _, z = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
    return y, z


def add_rmsnorm_npu_split(x, residual, weight, eps=1e-6):
    validate(x, residual, weight)
    return split_kernel(x, residual, weight, eps)


def add_rmsnorm_npu_fused(x, residual, weight, eps=1e-6):
    validate(x, residual, weight)
    return fused_kernel(x, residual, weight, eps)


CHECKED = dict(split=add_rmsnorm_npu_split, fused=add_rmsnorm_npu_fused)
KERNELS = dict(split=split_kernel, fused=fused_kernel)
