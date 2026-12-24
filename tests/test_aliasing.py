"""Probe the raw API as well as our explicit dense-input contract."""
import json
import argparse
from pathlib import Path
import torch
import torch_npu
from src.ascend_impl import CHECKED, KERNELS
from src.reference import inputs, LIMITS, compare, add_rmsnorm_reference


def storage(t):
    return t.untyped_storage().data_ptr()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for dtype in LIMITS:
        data = inputs(128, 1024, dtype)
        ref = add_rmsnorm_reference(*data)
        for path, op in CHECKED.items():
            dev = [t.to("npu") for t in data]
            first = op(*dev)
            saved = [t.cpu() for t in first]
            second = op(*dev)
            torch.npu.synchronize()
            record = dict(dtype=str(dtype)[6:], path=path,
                          unchanged=all(torch.equal(t.cpu(), orig) for t, orig in zip(dev, data)),
                          no_alias=len({storage(t) for t in (*dev, *first, *second)}) == 7,
                          repeat_exact=all(torch.equal(a.cpu(), b) for a, b in
                                           zip((*first, *second), saved*2)),
                          strides=[list(t.stride()) for t in (*dev, *first)])
            assert all(record[k] for k in ("unchanged", "no_alias", "repeat_exact")), record
            x, r, w = dev
            if path == "fused":
                y, inv, z = torch_npu.npu_add_rms_norm(x, r, w, 1e-6)
                inv_ref = torch.rsqrt(ref[1].square().mean(-1, keepdim=True)+1e-6)
                record.update(raw_shapes=[list(t.shape) for t in (y, inv, z)],
                              raw_types=[str(t.dtype) for t in (y, inv, z)],
                              rstd=compare(inv, inv_ref, dtype))
                assert record["rstd"]["passed"]
            view = torch.stack([x,x],-1)[...,0]
            assert not view.is_contiguous()
            record["view_stride"] = list(view.stride())
            try:
                op(view, r, w)
            except ValueError:
                record["wrapper_rejects_strided"] = True
            else:
                raise AssertionError("unexpected implicit conversion")
            # Exploratory call outside performance tests. An explicit copy is required by our adapter.
            try:
                actual = KERNELS[path](view, r, w, 1e-6)
                torch.npu.synchronize()
                record["raw_strided_ok"] = all(compare(a,b,dtype)["passed"] for a,b in zip(actual,ref))
            except RuntimeError as err:
                record["raw_error"] = str(err)[:300]
            dense = view.contiguous()
            record["explicit_copy_new_storage"] = storage(dense) != storage(view)
            assert all(compare(a,b,dtype)["passed"] for a,b in zip(op(dense,r,w),ref))
            records.append(record)
    (out/"aliasing.json").write_text(json.dumps(records,indent=2))
    print(json.dumps(records))


if __name__ == "__main__":
    main()
