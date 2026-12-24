"""Independent numeric reference. Do not round the sum to the input dtype."""
import torch


def add_rmsnorm_reference(x, residual, weight, eps=1e-6):
    z = x.float() + residual.float()
    inv_rms = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
    return z * inv_rms * weight.float(), z


# Acceptance bounds set before the first run, on quantized inputs vs FP32.
# atol + rtol * abs(reference), plus a global direction check on nonzero tensors.
LIMITS = {
    torch.bfloat16: (0.005, 0.020, 0.9999),
    torch.float16: (0.001, 0.003, 0.99999),
}


def compare(actual, ref, dtype):
    a, b = actual.detach().cpu().float(), ref.detach().cpu().float()
    assert a.shape == b.shape
    atol, rtol, min_cos = LIMITS[dtype]
    d = (a-b).abs()
    rel = d / b.abs().clamp_min(1e-6)
    na, nb = a.double().norm(), b.double().norm()
    cosine = (float((a.double()*b.double()).sum()/(na*nb))
              if na and nb else float(bool(na == nb)))
    passed = (torch.isfinite(a).all() and torch.isfinite(b).all()
              and (d <= atol + rtol*b.abs()).all() and cosine >= min_cos)
    return dict(max_abs=d.max().item(), mean_abs=d.mean().item(),
                max_rel=rel.max().item(), mean_rel=rel.mean().item(),
                cosine=cosine, passed=bool(passed))


def inputs(rows, hidden, dtype, seed=20261224):
    gen = torch.Generator().manual_seed(seed + 17*rows + hidden)
    def rand(*shape):
        return torch.randn(*shape, generator=gen)
    return (rand(rows, hidden).to(dtype), rand(rows, hidden).to(dtype),
            (1 + 0.1*rand(hidden)).to(dtype))
