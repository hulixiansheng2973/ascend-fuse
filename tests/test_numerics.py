"""Pre-register all tolerances in src.reference. Stop on any mismatch."""
import argparse
import csv
import itertools
from pathlib import Path
import torch
from src.ascend_impl import CHECKED
from src.reference import LIMITS, inputs, compare, add_rmsnorm_reference


def cases(quick=False):
    widths = [1024] if quick else [1024, 2048, 4096]
    rows = [1, 128] if quick else [1, 128, 4, 8, 16, 32, 512, 2048]
    return itertools.product(LIMITS, widths, rows)


def variants(x, r, w):
    yield "random", (x, r, w)
    if x.size(0) in (1, 128) and x.size(1) == 1024:
        yield "zero", (torch.zeros_like(x), torch.zeros_like(r), w)
        yield "cancel", (x, -x, w)
        yield "near_zero", (x * 1e-4, r * 1e-4, w)
        yield "3d", (x[None], r[None], w)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed, count, writer = [], 0, None
    with (args.out/"numerics.csv").open("w", newline="") as f:
        for dtype, h, n in cases(args.quick):
            for case, data in variants(*inputs(n, h, dtype)):
                ref = add_rmsnorm_reference(*data)
                for path, op in CHECKED.items():
                    device = [v.to("npu", copy=True) for v in data]
                    output = op(*device)
                    torch.npu.synchronize()
                    for name, actual, expect in zip(("y", "z"), output, ref):
                        assert actual.dtype == dtype and actual.shape == data[0].shape
                        row = dict(dtype=str(dtype)[6:], hidden=h, rows=n, case=case,
                                   path=path, output=name, **compare(actual, expect, dtype))
                        if writer is None:
                            writer = csv.DictWriter(f, list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        count += 1
                        if not row["passed"]:
                            failed.append(row)
                f.flush()
                del device, ref, output
    print(f"Numerics: {count} outputs, {len(failed)} failures")
    if failed:
        raise AssertionError(failed[:6])


if __name__ == "__main__":
    main()
