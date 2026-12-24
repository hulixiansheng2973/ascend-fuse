"""Reduce the traces without double-counting nested CPU activities (stdlib only)."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def analyze(d, calls):
    path, n, *suffix = d.name.split("_")
    k, = d.rglob("kernel_details.csv")
    kernels = read_csv(k)
    ops = read_csv(k.with_name("operator_details.csv"))
    trace = json.loads(k.with_name("trace_view.json").read_text(encoding="utf8"))
    enqueues = [r for r in trace if r.get("ph") == "X" and r["name"].startswith("Enqueue@")]
    names = Counter(r["Name"] for r in kernels)
    # Sum only top-level PyTorch ops. aclnn children/allocations are already included.
    cpu = [r for r in ops if r["Name"] in ("aten::add","npu::npu_rms_norm","npu::npu_add_rms_norm")]
    expected = calls * (2 if path == "split" else 1)
    if len(cpu) != expected or len(enqueues) != expected or len(kernels) < expected:
        raise ValueError((d, len(cpu), len(enqueues), names))
    if any(v % calls for v in names.values()):
        raise ValueError("Partial capture: " + str(names))
    width = len(kernels)//calls
    groups = [sum(float(r["Duration(us)"]) for r in kernels[i:i+width])
              for i in range(0,len(kernels),width)]
    return dict(path=path,rows=int(n),layout="strided" if suffix else "dense",
                calls=calls, kernels_per_call=width, enqueues_per_call=len(enqueues)/calls,
                kernel_sum_mean_us=sum(groups)/calls, kernel_sum_median_us=median(groups),
                host_op_mean_us=sum(float(r["Host Total Duration(us)"]) for r in cpu)/calls,
                enqueue_mean_us=sum(float(r["dur"]) for r in enqueues)/calls,
                kernel_counts=json.dumps(names,sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/profile"))
    parser.add_argument("--calls",type=int,default=20)
    args = parser.parse_args()
    rows = [analyze(d,args.calls) for d in sorted(args.out.iterdir()) if d.is_dir()]
    if len(rows) != 8:
        raise ValueError(f"Expected 8 traces, got {len(rows)}")
    with (args.out/"summary.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(*rows,sep="\n")


if __name__ == "__main__":
    main()
