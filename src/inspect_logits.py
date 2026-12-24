"""Replay the two early disagreements under identical cached histories."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.qwen_layer_adapter import PATHS, adapted
from src.model_bench import dump


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="/model/Qwen3-0.6B")
    parser.add_argument("--out",type=Path,default=Path("results/diagnostics"))
    args=parser.parse_args()
    chats=json.loads((args.out/"prompts.json").read_text(encoding="utf8"))
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                   dtype=torch.bfloat16,attn_implementation="eager").eval().to("npu")
    src=model.get_input_embeddings().weight
    dst=model.get_output_embeddings().weight
    report=dict(shared_weights=src.data_ptr()==dst.data_ptr(),
                equal_weights=bool(torch.equal(src.cpu(),dst.cpu())),probes=[])
    for j,step in [(1,15),(6,1)]:
        example=chats[j-1]
        teacher=example["outputs"]["native"]["tokens"]
        for path in PATHS:
            with adapted(model,path):
                cache=None
                for i in range(step):
                    ids=example["input_ids"] if i==0 else [teacher[i-1]]
                    out=model(input_ids=torch.tensor([ids],device="npu"),use_cache=True,
                              past_key_values=cache, logits_to_keep=1)
                    cache=out.past_key_values
                logits=out.logits[0,-1].float().cpu()
                best=int(logits.argmax())
                order=logits.argsort(descending=True,stable=True)[:5].tolist()
                row=dict(prompt=j,step=step,path=path,id=best,token=tok.decode([best]),
                         matches_original=best==example["outputs"][path]["teacher_top1"][step-1],
                         top_gap=float(logits[order[0]]-logits[order[1]]),
                         top5=[dict(id=k,token=tok.decode([k]),logit=float(logits[k])) for k in order])
                report["probes"].append(row)
                print(j,step,path,best,row["top5"][:2],row["matches_original"])
    dump(args.out/"divergence.json",report)


if __name__=="__main__":
    main()
