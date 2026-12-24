# 复现环境与模型来源

采集日为 2026-12-24，远端日志使用 UTC。数据见 [环境日志](results/env/environment.log) 和 [Python 包清单](results/env/packages.txt)。

| 项目 | 本次读取或执行的结果 |
|---|---|
| 运行环境 | Ascend 910B PyTorch Development Image 容器，工作目录 `/workspace/ascend-fuse`。发布的日志和 Profiler 目录统一以 `npu-host` 代替容器主机名 |
| NPU | 1 张 Ascend 910B2，物理编号 7，框架逻辑编号 0。24 个 Cube 核、48 个 Vector 核。设备报告健康，采集时未列出其他计算进程，未验证租期内独占 |
| HBM | npu-smi 65536 MB，torch.npu 设备属性 62420 MB。前者为板卡报告，后者为框架可见口径。模型表另报进程分配器峰值 MiB |
| 驱动及固件 | Software Version / npu-smi 25.2.1，Firmware 7.7.0.9.220，Compatibility OK |
| OS | Ubuntu 22.04.5 LTS，aarch64，Linux 5.15.0-25-generic |
| CANN | Toolkit 路径 `/usr/local/Ascend/cann-8.5.1`，runtime、ops_nn 和 HCCL 版本均为 8.5.1。没有执行多卡通信 |
| Python | `/usr/local/python3.11.14/bin/python`，Python 3.11.14。系统 `/usr/bin/python3` 为 3.10，缺少 torch |
| 框架 | PyTorch 2.9.0+cpu，torch_npu 2.9.0，Transformers 5.3.0，NumPy 2.4.3，tokenizers 0.22.2，safetensors 0.7.0。PyTorch 版本后缀来自基础包，NPU 后端由插件提供 |
| 运行设置 | `OMP_NUM_THREADS=4`，模型脚本另设 `torch.set_num_threads(1)`，HF 离线加载，eager Attention，无图编译，推理模式，batch=1。FP16 与 BF16 各执行 NPU 加法并同步，均返回 [2, 2] |
| 计时和分析 | `torch.npu.Event(enable_timing=True)`、`torch.npu.synchronize()`、`time.perf_counter_ns()`、`torch_npu.profiler` CPU + NPU 活动 |

## 模型指纹

本次读取实例预置的 `/model/Qwen3-0.6B`。本地缓存元信息写的是 ModelScope master，单凭该字符串无法固定版本。已用 [Hugging Face 官方文件清单](https://huggingface.co/api/models/Qwen/Qwen3-0.6B/revision/c1899de289a04d12100db370d81485cdf75e47ca?blobs=true) 核对模型及 tokenizer 的实际内容，对应 `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`。

- 两个大文件按 SHA-256 比较，权重以 `f47f7117` 开头，tokenizer.json 以 `aeb13307` 开头。完整哈希见 [校验清单](config/qwen3-0.6b.sha256)。
- config.json、generation_config.json、merges.txt、vocab.json 和 tokenizer_config.json 的 [Git blob ID](results/env/model.git-blobs) 与[官方快照](results/env/hf-revision-files.json)逐个相同。复跑时对全部七个文件使用 SHA-256。
- [实际配置](results/env/config.json) 为 28 层，隐藏维 1024，MLP 中间维 3072，16 个 Query 头、8 个 KV 头，每头维度 128，eps=1e-6。配置中的 4.51.0 是写出模型的 Transformers 版本，实测运行库为 5.3.0。
- 加载时 Transformers 提示输入嵌入与输出头都存在，未自动绑定。已比较实际权重，内容相同、存储独立，详见 [divergence.json](results/diagnostics/divergence.json)。所有路径复用同一个加载实例，不手动改绑。HBM 读数包含两份存储。

## 准备新实例

优先使用同一套驱动、CANN 和 torch_npu 配套镜像。运行脚本不会安装、升级或替换全局软件。包清单是环境快照，不能单靠 pip 恢复驱动。缺少模型时，可以在能访问 Hugging Face 的环境准备下列文件，再放到 NPU 机器的模型目录。

```bash
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --include model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json merges.txt vocab.json \
  --local-dir ./weights/Qwen3-0.6B
export MODEL_DIR="$PWD/weights/Qwen3-0.6B"
bash scripts/run.sh quick
```

在本次镜像中，非登录 shell 首次调用 npu-smi 缺少 `libc_sec.so`，使用登录 shell 并加载 `/usr/local/Ascend/ascend-toolkit/set_env.sh` 后恢复正常。[scripts/env.sh](scripts/env.sh) 设置工具链与解释器。若换镜像，先检查 `which python`、`npu-smi info` 和 [环境采集脚本](scripts/environment.sh) 的输出。若需要排查算子签名，查看实际 `torch.ops.npu.npu_add_rms_norm.default._schema` 及 CANN 的 `aclnnop/level2/aclnn_add_rms_norm.h`。
