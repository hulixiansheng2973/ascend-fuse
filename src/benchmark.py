"""NPU stream-event and independently synchronized wall-time measurements."""
import argparse
import csv
import random
import time
from pathlib import Path
import numpy as np
import torch
from src.ascend_impl import KERNELS, validate
from src.reference import inputs
from tests.test_numerics import cases


def validate_results(out, tasks):
    with (out/"numerics.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert checks and all(r["passed"] == "True" for r in checks)
    covered = {(r["dtype"], int(r["hidden"]), int(r["rows"]), r["path"], r["output"])
               for r in checks if r["case"] == "random"}
    for dt, h, n in tasks:
        for method in KERNELS:
            for tensor in ("y", "z"):
                if (str(dt)[6:], h, n, method, tensor) not in covered:
                    raise RuntimeError("Missing a correctness check. Run tests.test_numerics first.")


def measure(op, inp, warmup, blocks, inner):
    sync = torch.npu.synchronize
    events = [torch.npu.Event(enable_timing=True) for _ in range(blocks+1)]
    for event in events:
        event.record()  # allocate before measurement
    for _ in range(warmup):
        op(*inp)
    sync()
    events[0].record()
    for i in range(blocks):
        for _ in range(inner):
            op(*inp)
        events[i+1].record()
    sync()
    stream = [a.elapsed_time(b)*1000/inner for a,b in zip(events, events[1:])]
    if min(stream) <= 0:
        raise RuntimeError("Invalid event interval")
    wall = []
    for i in range(blocks):
        sync()
        start = time.perf_counter_ns()
        for _ in range(inner):
            op(*inp)
        sync()
        wall.append((time.perf_counter_ns()-start)*1e-3/inner)
    return stream, wall


def scenario(n):
    if n == 8:
        return "decode_or_prefill"
    return "decode" if n in (1,4,16) else "prefill"


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--blocks", type=int, default=20)
    p.add_argument("--inner", type=int, default=10)
    p.add_argument("--warmup", type=int, default=50)
    args = p.parse_args()
    tasks = list(cases(args.quick))
    validate_results(args.out, tasks)
    rng = random.Random(20261224)
    writer = None
    with (args.out/"micro.csv").open("w", newline="") as f:
        for repeat in range(args.rounds):
            if repeat:
                rng.shuffle(tasks)
            for i, (dt,h,n) in enumerate(tasks):
                data = [v.to("npu") for v in inputs(n,h,dt)]
                validate(*data)
                order = list(KERNELS)
                if (i + repeat) % 2:
                    order.reverse()
                for slot,path in enumerate(order):
                    stream, wall = measure(KERNELS[path], (*data,1e-6), args.warmup,
                                           args.blocks,args.inner)
                    for j,(e,w) in enumerate(zip(stream,wall)):
                        row = dict(dtype=str(dt)[6:], hidden=h, rows=n, scenario=scenario(n),
                                   path=path, repeat=repeat+1, slot=slot, block=j+1,
                                   warmup=args.warmup, inner=args.inner, event_us=e, host_us=w)
                        if writer is None:
                            writer=csv.DictWriter(f,list(row))
                            writer.writeheader()
                        writer.writerow(row)
                f.flush()
            print(f"Round {repeat+1}: {len(tasks)} shape/dtype pairs")
    summarize(args.out)


def summarize(out):
    with (out/"micro.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = sorted({(r["dtype"],int(r["hidden"]),int(r["rows"])) for r in rows})
    writer = None
    with (out.parent/"summary.csv").open("w", newline="") as f:
        for dt,h,n in keys:
            row = dict(dtype=dt, hidden=h, rows=n, scenario=scenario(n))
            group = [r for r in rows if (r["dtype"],int(r["hidden"]),int(r["rows"]))==(dt,h,n)]
            for metric in ("event","host"):
                med = {}
                for path in KERNELS:
                    times = [float(r[metric+"_us"]) for r in group if r["path"] == path]
                    med[path] = float(np.median(times))
                    row.update({f"{metric}_{path}_us":med[path],
                                f"{metric}_{path}_p95_us":float(np.percentile(times,95))})
                row[metric+"_speedup"] = med["split"]/med["fused"]
                row[metric+"_change_pct"] = 100*(med["fused"]/med["split"]-1)
            if writer is None:
                writer=csv.DictWriter(f,list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
