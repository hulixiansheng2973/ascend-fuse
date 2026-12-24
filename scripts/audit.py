"""Recompute experiment checks from CSV/JSON. No NPU or third-party packages needed."""
import csv
from collections import Counter
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def percentile(xs, q=.95):
    xs=sorted(xs)
    k=(len(xs)-1)*q
    lo=int(k)
    return xs[lo]+(k-lo)*(xs[min(lo+1,len(xs)-1)]-xs[lo])


def check(root):
    manifest=Path(__file__).resolve().parent.parent/"config/qwen3-0.6b.sha256"
    assert (root/"env/model.sha256").read_text().splitlines()==manifest.read_text().splitlines()
    n=read(root/"raw/numerics.csv")
    assert len(n)==256 and all(i["passed"]=="True" for i in n)
    alias=json.loads((root/"raw/aliasing.json").read_text())
    assert len(alias)==4 and all(a[k] for a in alias for k in
             ["unchanged","no_alias","repeat_exact","wrapper_rejects_strided","explicit_copy_new_storage"])
    micro=read(root/"raw/micro.csv")
    summary=read(root/"summary.csv")
    assert len(micro)==9600 and len(summary)==48
    for r in summary:
        matches=[i for i in micro if all(r[k]==i[k] for k in ("rows","hidden","dtype"))]
        for path in ("split","fused"):
            group=[i for i in matches if i["path"]==path]
            assert Counter(i["repeat"] for i in group)=={str(k):20 for k in range(1,6)}
            for metric in ("event","host"):
                x=[float(i[metric+"_us"]) for i in group]
                assert min(x)>0 and all(map(isfinite,x))
                assert isclose(median(x),float(r[f"{metric}_{path}_us"]))
                assert isclose(percentile(x),float(r[f"{metric}_{path}_p95_us"]))
        for metric in ("event","host"):
            ratio=float(r[metric+"_split_us"])/float(r[metric+"_fused_us"])
            assert isclose(ratio,float(r[metric+"_speedup"]))
            assert isclose(100*(1/ratio-1),float(r[metric+"_change_pct"]),abs_tol=1e-9)
    print("PASS | 256 outputs, 4 alias checks, 9600 timing rows, 48 configurations")
    traces=read(root/"traces/summary.csv")
    assert len(traces)==8
    for t in traces:
        ident=t["path"]+"_"+t["rows"]+("_strided" if t["layout"]=="strided" else "")
        file,=(root/"traces"/ident).rglob("kernel_details.csv")
        tasks=read(file)
        assert Counter(i["Name"] for i in tasks)==json.loads(t["kernel_counts"])
        width=int(t["kernels_per_call"])
        assert len(tasks)==20*width
        assert [i["Name"] for i in tasks]==[i["Name"] for i in tasks[:width]]*20
        times=[sum(float(i["Duration(us)"]) for i in tasks[j:j+width]) for j in range(0,len(tasks),width)]
        assert isclose(median(times),float(t["kernel_sum_median_us"]))
    print("PASS | 8 independent profiler captures, 20 complete operator sequences each")
    for exp in ("model","confirm"):
        folder=root/exp
        for name,expected in (("layer_checks",6),("logit_checks",96)):
            data=read(folder/(name+".csv"))
            assert len(data)==expected and all(r["passed"]=="True" for r in data)
        for level in ("layer","model"):
            data=read(folder/(level+"_raw.csv"))
            fields=(["event_us","wall_us"] if level=="layer" else
                    ["ttft_ms","tpot_ms","total_ms","tok_s","peak_alloc_mib","peak_reserved_mib"])
            assert len(data)==(60 if level=="layer" else 50)
            for r in read(folder/(level+"_summary.csv")):
                group=[i for i in data if i["path"]==r["path"] and i.get("n")==r.get("n")]
                assert len(group)==10 and len({i["round"] for i in group})==10
                for m in fields:
                    xs=[float(i[m]) for i in group]
                    assert isclose(float(r[m+"_median"]),median(xs))
                    assert isclose(float(r[m+"_p95"]),percentile(xs))
        for i in data:
            assert int(i["output_tokens"])==16 and int(i["input_tokens"])==128
            assert i["same_as_path_check"]=="True"
            assert isclose(float(i["ttft_ms"])+15*float(i["tpot_ms"]),float(i["total_ms"]))
            assert isclose(16000/float(i["total_ms"]),float(i["tok_s"]))
        print(exp,"| tokens matching native",sum(int(i["matched"]) for i in data),"/",len(data)*16)
        for a,b in (("split","fused"),("cross_split","cross_fused"),("native","cross_fused")):
            def per(path):
                return {i["round"]:float(i["total_ms"]) for i in data if i["path"]==path}
            x,y=per(a),per(b)
            print(f"  {a} -> {b} | total change {100*(median(y.values())/median(x.values())-1):+.3f}% "
                  f"| faster in {sum(y[k]<v for k,v in x.items())}/10 paired rounds")
    if (root/"logits.sha256").exists():
        sums={s.split()[0] for s in (root/"logits.sha256").read_text().splitlines()}
        assert sums=={hashlib.sha256((root/"confirm/logits.npz").read_bytes()).hexdigest()}
    prompts=read(root/"diagnostics/text_checks.csv")
    assert len(prompts)==36
    for a,b in (("split","fused"),("cross_split","cross_fused"),("native","cross_fused")):
        subset=[r for r in prompts if r["ref"]==a and r["path"]==b]
        assert len(subset)==6
        print(a,"->",b,"| chat tokens matched",sum(int(r["matched"]) for r in subset),"/ 96")
    assert len(read(root/"diagnostics/spans.csv"))==40
    probes=json.loads((root/"diagnostics/divergence.json").read_text(encoding="utf8"))["probes"]
    assert len(probes)==10
    print("Replayed top-1 matches",sum(r["matches_original"] for r in probes),"/ 10")
    print("PASS | timing identities and per-round summaries reproduced")


if __name__=="__main__":
    if not __debug__:
        sys.exit("Run without -O to enable assertions")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))
