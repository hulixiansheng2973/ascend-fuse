# AscendFuse · Qwen3 推理中的 AddRMSNorm 融合

在单张 Ascend 910B2 上，使用官方 `torch_npu.npu_add_rms_norm` 融合残差加法与 RMSNorm，并在 Qwen3-0.6B 的 28 层 Decoder 中比较五种执行路径。适配器只作用于当前模型实例，保持 Attention、KV Cache 策略和 Transformers 安装文件不变。

[实验报告](docs/实验报告.md) · [运行环境](environment.md) · [模型适配器](src/qwen_layer_adapter.py) · [性能数据](results/) · [复算结果](results/audit.log)

## 实测结果

在 BF16、batch=1、输入 128 个 token、生成 16 个 token 的条件下，**跨层融合使整次请求的时延中位数降低 1.99%～2.17%**。四组实验各测 10 轮，40 轮配对请求的时延均有下降。

| 测量范围 | 对照路径 | 时延中位数降幅 |
|---|---|---:|
| 单算子，解码形状 `[1, 1024]` | Add + RMSNorm → AddRMSNorm | 27.84% |
| 单算子，预填充形状 `[128, 1024]` | Add + RMSNorm → AddRMSNorm | 27.73% |
| 整模，保持跨层残差传递方式一致 | `cross_split` → `cross_fused` | 1.99%～2.17% |
| 整模，包含归一化实现和残差传递方式的变化 | `native` → `cross_fused` | 9.11%～10.57% |

单算子数据取自主实验的 [48 组微基准](results/summary.csv)。整模范围覆盖主实验及[完整复跑](results/full-1/pipeline.log)。评估融合本身的收益时，应使用第三行的同条件对照。

![主实验两次独立整模运行的逐轮变化](results/figures/model.png)

FP16 和 BF16 的 [256 项算子数值检查](results/raw/numerics.csv)全部通过。固定输入的续写一致，但部分对话提示下，接近的候选分数会改变贪心解码结果。详见[分歧回放](results/diagnostics/divergence.json)。

## 离线复核

只需 Python 3.10 及以上版本的标准库，无需 NPU。在仓库根目录运行以下命令。

```bash
python scripts/audit.py results
python scripts/audit.py results/full-1
```

该命令从原始 CSV 和 trace 明细重算中位数、P95、配对轮次与生成时延恒等式，检查输出、哈希及分歧回放。重画两张图可执行 `python scripts/figures.py results`，本地需 Matplotlib 和中文字体。图已放在 [results/figures](results/figures/)。

## 在 910B2 上复跑

使用[已验证的运行环境](environment.md)，在工程根目录执行以下命令。模型目录可用 `MODEL_DIR` 设置。脚本离线加载已有权重，先检查 7 个文件的哈希，输出写入新的时间戳目录。支持第二个参数指定一个尚不存在的目录。

```bash
export MODEL_DIR=/model/Qwen3-0.6B
bash scripts/run.sh quick
bash scripts/run.sh full
```

- **quick** 验证环境、存储行为、两个真实形状、两种精度和五条模型路径。模型只生成 4 个 token 做冒烟检查。已保存[本次复跑日志](results/quick.log)。
- **full** 覆盖 48 组形状与精度、8 份 Profiler 采集、两次各 10 轮的层与整模计时、6 条中英文提示、分歧回放和离线审计。执行期间避免同卡并行作业。需要保留约 1 GB 工作空间，不含镜像和权重。
- 当次生成的 `runs/<时间>-full/` 对应仓库中的 `results/`。正式测量始终关闭 Profiler。检查 `pipeline.log` 最后一行和其中的 `PASS` 记录。不要用快速测试的数字代替正式结果。
- 要载入其他模型版本，请先在独立分支更新模型清单并重新验证。当前结果只适用于文中锁定的模型与环境。

### 单步定位

完整流程及真实参数见 [scripts/run.sh](scripts/run.sh)。以下命令只复现算子部分，目录名可换成新的空路径。

```bash
source scripts/env.sh
D="runs/ops-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$D/raw"
python -m tests.test_aliasing --out "$D/raw"
python -m tests.test_numerics --out "$D/raw"
python -m src.benchmark --out "$D/raw"
python -m profiling.profile_ops --out "$D/traces"
python -m profiling.analyze --out "$D/traces"
```

把模型层接入读成三步。先看 [reference.py](src/reference.py) 和 [ascend_impl.py](src/ascend_impl.py) 中的双输出。再看 [qwen_layer_adapter.py](src/qwen_layer_adapter.py) 中 `cross` 如何延迟 MLP 残差。最后看 [model_bench.py](src/model_bench.py) 的 `request`，首 token 后同步一次，生成完再同步。适配器仅用于推理，同一个模型实例不可并发切换，不支持跨层模式同时抓取全部中间层输出。

## 原始证据导航

| 问题 | 文件 |
|---|---|
| 用的是什么设备和权重？ | [环境输出](results/env/environment.log)、[依赖](results/env/packages.txt)、[模型校验](results/env/model.sha256)、[官方版本元数据](results/env/hf-revision-files.json) |
| 数值和残差是否正确？ | [256 条数值记录](results/raw/numerics.csv)、[共享存储与步长](results/raw/aliasing.json) |
| 怎么得出单算子降幅？ | [9600 行原始样本](results/raw/micro.csv)、[48 组汇总](results/summary.csv)、[基准代码](src/benchmark.py) |
| 少了哪些任务？ | [Profiler 汇总](results/traces/summary.csv)、[原始 trace 与任务明细](results/traces/)、[解析代码](profiling/analyze.py) |
| 测的是层还是模型？ | [首轮原始层时延](results/model/layer_raw.csv)、[首轮请求](results/model/model_raw.csv)、[复测层时延](results/confirm/layer_raw.csv)、[复测请求](results/confirm/model_raw.csv) |
| 生成有没有分歧？ | [固定输入](results/confirm/settings.json)、[逐步 logits](results/confirm/logit_checks.csv)、[自由生成](results/confirm/greedy.json)、[对话对照](results/diagnostics/text_checks.csv)、[候选分数](results/diagnostics/divergence.json) |
| 怎么解释整模上限？ | [模型内主机计时](results/diagnostics/spans.csv)、[独立诊断代码](src/diagnostics.py) |
| 各阶段使用了哪个版本？ | [代码提交记录](results/commits.txt)、[实验报告的版本表](docs/实验报告.md) |

[完整复跑目录](results/full-1/)保留了 CSV、Profiler 时间线和运行日志。四组测量生成的 logits 文件具有相同的 [SHA-256](results/logits.sha256)，仓库保留[一份副本](results/confirm/logits.npz)。模型权重、系统镜像和 CANN 采集的原始二进制文件不包含在仓库中。

## 适用范围

本项目使用官方融合算子，测试范围为单卡、单请求和 eager 推理。结果未覆盖自研 Ascend C 内核、并发服务、量化、训练或多卡场景。短序列生成对照不能替代模型质量评测。
