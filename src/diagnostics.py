"""Untimed text checks and a separate host-span diagnostic, never benchmark samples."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src import qwen_layer_adapter as adapter
from src.model_bench import request, table, dump, agreement, compare, rotate


PROMPTS = [
    "请用一句话解释为什么天空看起来是蓝色的。",
    "Write a Python function that returns the sum of all even numbers in a list.",
    "把下面的句子翻译为英文：下雨时，我们在图书馆里读书。",
    "What is the difference between prefill and decode in an LLM?",
    "某书店有23本书，上午卖出7本，下午又进货12本。现在有几本？请给出算式。",
    "请列举三个减少推理延迟的方法。",
]


def text_checks(model, tokenizer, out):
    rows, examples = [], []
    for j,prompt in enumerate(PROMPTS):
        rendered = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                                tokenize=False,add_generation_prompt=True,
                                                enable_thinking=False)
        ids = tokenizer(rendered,return_tensors="pt",add_special_tokens=False).input_ids.to("npu")
        example = dict(prompt=prompt, input_ids=ids.cpu().tolist()[0], outputs={})
        free, common = {}, {}
        for path in adapter.PATHS:
            with adapter.adapted(model,path):
                teacher = torch.tensor([free["native"]],device="npu") if free else None
                _, predicted, logits = request(model,ids,16,collect=True,teacher=teacher)
                if teacher is None or predicted == free["native"]:
                    actual = predicted
                else:
                    _,actual,_ = request(model,ids,16)
                free[path] = actual
                common[path] = logits
                example["outputs"][path] = dict(tokens=actual, teacher_top1=predicted,
                                               text=tokenizer.decode(actual))
            references = [] if path == "native" else ["native"]
            if path.endswith("fused"):
                references.append(path.replace("fused","split"))
            for ref in references:
                match = agreement(actual,free[ref])
                stats = [compare(a,b,"logits") for a,b in zip(common[path],common[ref])]
                rows.append(dict(prompt_id=j+1,path=path,ref=ref,**match,
                                 common_top1_matches=int((logits.argmax(-1)==common[ref].argmax(-1)).sum()),
                                 min_cosine=min(s["cosine"] for s in stats),
                                 max_rel_l2=max(s["rel_l2"] for s in stats),
                                 steps_passing=sum(s["passed"] for s in stats)))
        examples.append(example)
        dump(out/"prompts.json", examples)
        table(out/"text_checks.csv", rows)
        print("Chat check", j+1,flush=True)


def spans(model, ids, out):
    # CPU timestamps around the actual adapter. No synchronization between layers.
    # Ratio to synchronized wall time is a host-side proxy only, not NPU utilization.
    original = adapter._add_norm
    paths = adapter.PATHS[1:]
    samples = []
    intervals = []
    def track(*args):
        t = time.perf_counter_ns()
        result = original(*args)
        intervals.append(time.perf_counter_ns()-t)
        return result
    with patch.object(adapter,"_add_norm",track):
        for r in range(6):
            for path in rotate(paths,r):
                with adapter.adapted(model,path):
                    intervals.clear()
                    timing, _, _ = request(model,ids,16)
                    per = 56 if path.startswith("cross_") else 28
                    assert len(intervals)==16*per
                    if not r:
                        continue
                    for phase,part,wall in [("prefill",intervals[:per],timing["ttft_ms"]),
                                            ("decode",intervals[per:],timing["tpot_ms"]*15)]:
                        samples.append(dict(round=r,path=path,phase=phase,num_calls=len(part),
                                            wall_ms=wall,wrapper_ms=sum(part)/1e6,
                                            wrapper_share=sum(part)/1e6/wall))
    table(out/"spans.csv",samples)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",default="/model/Qwen3-0.6B")
    p.add_argument("--settings",type=Path,default=Path("results/confirm/settings.json"))
    p.add_argument("--out",type=Path,default=Path("results/diagnostics"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.npu.set_device(0)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                 dtype=torch.bfloat16,attn_implementation="eager").eval().to("npu")
    ids=torch.tensor([json.loads(args.settings.read_text())["prompt_ids"]],device="npu")
    spans(model,ids,args.out)
    text_checks(model,tok,args.out)


if __name__ == "__main__":
    main()
