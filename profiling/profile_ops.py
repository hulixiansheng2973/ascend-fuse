"""Independent torch_npu.profiler captures, one isolated operator path per trace."""
import argparse
from pathlib import Path
import torch
import torch_npu
from src.reference import inputs
from src.ascend_impl import KERNELS


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/profile"))
    p.add_argument("--calls", type=int, default=20)
    args = p.parse_args()
    prof = torch_npu.profiler
    for n,strided in ((1,False),(128,False),(2048,False),(128,True)):
        data = [v.to("npu") for v in inputs(n,1024,torch.bfloat16)]
        if strided:
            data[0] = torch.stack([data[0],data[0]],-1)[...,0]
        for path,op in KERNELS.items():
            root = args.out/f"{path}_{n}{'_strided' if strided else ''}"
            root.mkdir(parents=True,exist_ok=False)
            for _ in range(50):
                op(*data,1e-6)
            torch.npu.synchronize()
            print("capture",root, "calls",args.calls,"stride",data[0].stride(),flush=True)
            with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                        schedule=prof.schedule(wait=0,warmup=1,active=1,repeat=1),
                        experimental_config=prof._ExperimentalConfig(export_type=prof.ExportType.Text),
                        record_shapes=True, with_stack=False, profile_memory=False,
                        on_trace_ready=prof.tensorboard_trace_handler(str(root.resolve()),
                                                                     analyse_flag=True)) as ctx:
                op(*data,1e-6)
                torch.npu.synchronize()
                ctx.step()
                for _ in range(args.calls):
                    op(*data,1e-6)
                torch.npu.synchronize()
                ctx.step()
            torch.npu.synchronize()


if __name__ == "__main__":
    main()
