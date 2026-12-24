"""Single-card BF16 Qwen3 inference. Run with python -m src.model_bench.

Layer measurements replay the original first-layer call with no cache. The
full model uses a fresh HF DynamicCache per request. Timers exclude all CPU
tokenization, reference comparisons, disk I/O and token transfers to CPU.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.qwen_layer_adapter import adapted, PATHS


# Predeclared screening gates for numerical fidelity on this fixed input.
# Not a language quality or bitwise-equivalence test. The logit screen allows
# for BF16 rounding accumulated over 28 decoder blocks and is checked per step.
GATES = {"layer": dict(min_cos=0.999, max_rel_l2=0.04),
         "logits": dict(min_cos=0.99, max_rel_l2=0.15)}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(out, ref, kind):
    if out.shape != ref.shape:
        raise ValueError(f"shape mismatch: {out.shape}, {ref.shape}")
    # CPU FP64 accumulation prevents cosine drift on long BF16 vectors.
    x, y = (t.detach().cpu().double().flatten() for t in (out, ref))
    d = (x - y).abs()
    rel = d / y.abs().clamp_min(1e-6)
    cosine = float(torch.nn.functional.cosine_similarity(x, y, dim=0).clamp(-1,1))
    rel_l2 = float(d.norm() / y.norm().clamp_min(1e-12))
    finite = bool(x.isfinite().all() and y.isfinite().all())
    gate = GATES[kind]
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                max_rel=float(rel.max()), mean_rel=float(rel.mean()),
                rel_l2=rel_l2, cosine=cosine, finite=finite,
                passed=finite and cosine >= gate["min_cos"] and rel_l2 <= gate["max_rel_l2"])


def rotate(paths, r):
    i = r % len(paths)
    return paths[i:] + paths[:i]


def summarize(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    results = []
    for key, group in groups.items():
        result = dict(zip(keys, key), rounds=len(group))
        for metric in metrics:
            values = [r[metric] for r in group]
            result[metric + "_median"] = statistics.median(values)
            result[metric + "_p95"] = float(np.percentile(values, 95))
        results.append(result)
    return results


def first_layer_call(model, ids):
    """Get the real embeddings, masks and RoPE from the unmodified network."""
    layer = model.model.layers[0]
    captured = []

    def capture(module, inputs, kwargs):
        captured.append((inputs, kwargs))

    handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    (inputs, kwargs), = captured
    assert kwargs.get("past_key_values") is None
    return lambda: layer(*inputs, **kwargs)


def layer_batch(run, warmup, iters):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(warmup):
        run()
    torch.npu.synchronize()
    start.record()
    for _ in range(iters):
        run()
    end.record()
    torch.npu.synchronize()
    device_us = start.elapsed_time(end) * 1000 / iters
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        run()
    torch.npu.synchronize()
    wall_us = (time.perf_counter_ns() - t0) / 1000 / iters
    return dict(event_us=device_us, wall_us=wall_us, warmup=warmup, iters=iters)


def layers(model, ids, args):
    checks, records = [], []
    for n in (1, 128):
        run = first_layer_call(model, ids[:, :n])
        native = run().cpu()
        candidates = {}
        for path in PATHS[:3]:
            with adapted(model, path):
                candidates[path] = run().cpu()
        for path, base in [("split", "native"), ("fused", "native"), ("fused", "split")]:
            ref = native if base == "native" else candidates[base]
            checks.append(dict(layer=0, n=n, path=path, reference=base,
                               **compare(candidates[path], ref, "layer")))
        table(args.out / "layer_checks.csv", checks)
        if not all(c["passed"] for c in checks):
            raise RuntimeError("Layer screen failed; see layer_checks.csv")
        for r in range(args.rounds):
            for order, path in enumerate(rotate(PATHS[:3], r)):
                with adapted(model, path):
                    timings = layer_batch(run, args.warmup, args.iters)
                records.append(dict(layer=0, n=n, path=path, round=r+1, order=order+1, **timings))
            table(args.out / "layer_raw.csv", records)
        print(f"Layer 0, N={n}, checks and timing complete", flush=True)
    summary = summarize(records, ["layer", "n", "path"], ["event_us", "wall_us"])
    table(args.out / "layer_summary.csv", summary)
    print(json.dumps(summary), flush=True)


def request(model, ids, steps, *, collect=False, teacher=None):
    """Token zero comes from prefill. Keep the generated tokens on the NPU."""
    logits, generated = [], []
    token, cache = ids, None
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    t0 = time.perf_counter_ns()
    for i in range(steps):
        output = model(input_ids=token, use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = output.past_key_values
        last = output.logits[:, -1, :]
        token = last.argmax(dim=-1, keepdim=True)
        generated.append(token)
        if i == 0:
            torch.npu.synchronize()
            first = time.perf_counter_ns()
        if collect:
            logits.append(last)
        if teacher is not None:
            token = teacher[:, i:i+1]
    torch.npu.synchronize()
    finish = time.perf_counter_ns()
    peak = torch.npu.max_memory_allocated() / 2**20
    reserved = torch.npu.max_memory_reserved() / 2**20
    if cache is None or int(cache.get_seq_length()) != ids.size(1) + steps - 1:
        raise RuntimeError("Incorrect KV cache length")
    ms = (finish - t0) / 1e6
    timings = dict(ttft_ms=(first-t0)/1e6, tpot_ms=(finish-first)/1e6/(steps-1),
                   total_ms=ms, tok_s=steps*1000/ms, peak_alloc_mib=peak,
                   peak_reserved_mib=reserved)
    tokens = torch.cat(generated, dim=1).cpu()[0].tolist()
    return timings, tokens, torch.cat(logits).cpu() if collect else None


def agreement(tokens, ref):
    different = [i+1 for i, (a, b) in enumerate(zip(tokens, ref)) if a != b]
    return dict(matched=len(ref)-len(different), total=len(ref),
                first_difference_1based=different[0] if different else None)


def validate_model(model, tokenizer, ids, args, paths):
    # Compute comparable logits at each step by always feeding the native
    # history. Report free-running greedy drift separately.
    logits, tokens, checks = {}, {}, []
    teacher = None
    for path in paths:
        with adapted(model, path):
            _, predicted, logits[path] = request(model, ids, args.tokens, collect=True, teacher=teacher)
            if path == "native":
                native = predicted
                teacher = torch.tensor([native], device=ids.device, dtype=torch.long)
            if predicted == native:
                actual = predicted
            else:
                _, actual, _ = request(model, ids, args.tokens)
        tokens[path] = dict(ids=actual, text=tokenizer.decode(actual),
                            teacher_predicted_ids=predicted, vs_native=agreement(actual, native))
        references = ["native"] if path != "native" else []
        if path.endswith("fused"):
            base = path.replace("fused", "split")
            references.append(base)
            tokens[path]["vs_split"] = agreement(actual, tokens[base]["ids"])
        for ref in references:
            for i, (x, y) in enumerate(zip(logits[path], logits[ref])):
                checks.append(dict(path=path, reference=ref, token_1based=i+1,
                                   top1=int(x.argmax()), ref_top1=int(y.argmax()),
                                   **compare(x, y, "logits")))
        dump(args.out / "greedy.json", tokens)
        table(args.out / "logit_checks.csv", checks)
        print("Validation", path, tokens[path]["vs_native"], flush=True)
    # Store the actual BF16-aligned logits losslessly as FP32 (one row per step).
    np.savez_compressed(args.out / "logits.npz", **{p: x.float().numpy() for p, x in logits.items()})
    failed = {c["path"] for c in checks if not c["passed"]}
    if failed:
        print("Numerical gate excluded", sorted(failed), flush=True)
    return tokens, tuple(p for p in paths if p not in failed)


def full_model(model, tokenizer, ids, args):
    paths = PATHS[:3] if args.no_cross else PATHS
    tokens, accepted = validate_model(model, tokenizer, ids, args, paths)
    for path in accepted:
        with adapted(model, path):
            for _ in range(args.request_warmup):
                request(model, ids, args.tokens)
    rows = []
    for r in range(args.rounds):
        for order, path in enumerate(rotate(accepted, r)):
            with adapted(model, path):
                timings, actual, _ = request(model, ids, args.tokens)
            rows.append(dict(path=path, round=r+1, order=order+1, input_tokens=ids.size(1),
                             output_tokens=args.tokens, **timings,
                             same_as_path_check=actual == tokens[path]["ids"],
                             **agreement(actual, tokens["native"]["ids"]), ids=json.dumps(actual)))
        table(args.out / "model_raw.csv", rows)
        print("Full model round", r+1, flush=True)
    metrics = ["ttft_ms", "tpot_ms", "total_ms", "tok_s", "peak_alloc_mib", "peak_reserved_mib"]
    summary = summarize(rows, ["path"], metrics)
    table(args.out / "model_summary.csv", summary)
    print(json.dumps(summary), flush=True)
    if accepted != paths:
        raise RuntimeError("Some routes failed the logit screen; inspect logit_checks.csv")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/model/Qwen3-0.6B")
    p.add_argument("--out", type=Path, default=Path("results/model"))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--iters", type=int, default=100, help="calls per layer timing batch")
    p.add_argument("--warmup", type=int, default=20, help="layer warmups per batch")
    p.add_argument("--request-warmup", type=int, default=1)
    p.add_argument("--no-cross", action="store_true")
    p.add_argument("--only", choices=["all", "layer", "model"], default="all")
    args = p.parse_args()
    if args.tokens < 2 or min(args.iters, args.rounds, args.warmup, args.request_warmup) < 1:
        p.error("Need positive sizes and at least two generated tokens")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval().to("npu:0")
    c = model.config
    assert (c.model_type, c.hidden_size, c.num_hidden_layers, c.rms_norm_eps) == ("qwen3", 1024, 28, 1e-6)
    assert model.model.layers[0].post_attention_layernorm.weight.dtype == torch.bfloat16
    text = "The positive integers in ascending order are " + ", ".join(map(str, range(1, 100)))
    prompt = tokenizer.encode(text, add_special_tokens=False)[:128]
    assert len(prompt) == 128
    ids = torch.tensor([prompt], dtype=torch.long, device="npu:0")
    dump(args.out / "settings.json", dict(
        args=vars(args), gates=GATES, seed=1234, torch=torch.__version__, npu=torch_npu.__version__,
        device=torch.npu.get_device_name(0), transformers=transformers.__version__,
        dtype=str(model.dtype), hidden=c.hidden_size, eps=c.rms_norm_eps, layers=c.num_hidden_layers,
        attention=c._attn_implementation, prompt=tokenizer.decode(prompt), prompt_ids=prompt,
        batch=1, cache="HF DynamicCache fresh per request; layer replay without cache",
        decoding="greedy argmax on device, fixed length, EOS ignored, no sampling",
        sync="layer: separate Event and wall batches; model: wall sync at start, first token and end",
        hbm="torch.npu peak allocated/reserved MiB; includes weights; process allocator only",
        p95="linear percentile of round-level means (layer) or per-request values (model)"))
    if args.only != "model":
        layers(model, ids, args)
    if args.only != "layer":
        full_model(model, tokenizer, ids, args)


if __name__ == "__main__":
    main()
