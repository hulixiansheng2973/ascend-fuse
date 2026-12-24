#!/usr/bin/env bash
set -e
source scripts/env.sh
out=${1:-results/env}
mkdir -p "$out"
{
  date -u -Iseconds
  hostname
  uname -srmo
  cat /etc/os-release
  python --version
  which python
  npu-smi info
  board=$(npu-smi info | awk '/910B/ {print $2; exit}')
  npu-smi info -t board -i "${board:-0}" | grep -Ei 'Version|Name|Compatibility'
  readlink -f /usr/local/Ascend/cann
  for part in runtime hccl ops_nn; do
    echo "$part"
    head -1 "/usr/local/Ascend/cann/share/info/$part/version.info"
  done
  grep -E 'Development Image|CANN Version' /entrypoint.sh || true
  python - <<'PY'
import torch, torch_npu, transformers
from pathlib import Path
import hashlib
print("torch",torch.__version__,"torch_npu",torch_npu.__version__,"transformers",transformers.__version__)
print("devices",torch.npu.device_count(),torch.npu.get_device_name(),torch.npu.get_device_properties(0))
print("schema",torch.ops.npu.npu_add_rms_norm.default._schema,torch.ops.npu.npu_rms_norm.default._schema)
print("bf16",torch.npu.is_bf16_supported())
for dt in (torch.float16,torch.bfloat16):
    a=torch.ones(2,dtype=dt,device='npu')
    b=a+a
    torch.npu.synchronize()
    assert b.cpu().tolist()==[2.,2.]
    print("sanity",dt,b.cpu().tolist(),"synchronized")
p=Path(transformers.__file__).parent/'models/qwen3/modeling_qwen3.py'
print('modeling_qwen3.py',hashlib.sha256(p.read_bytes()).hexdigest())
PY
} > "$out/environment.log" 2>&1
python -m pip list --format freeze > "$out/packages.txt"
cp "$MODEL_DIR/config.json" "$out/config.json"
(cd "$MODEL_DIR"; sha256sum config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors) > "$out/model.sha256"
(cd "$MODEL_DIR"; for f in config.json tokenizer_config.json generation_config.json merges.txt vocab.json; do echo "$f $(git hash-object "$f")"; done) > "$out/model.git-blobs"
cat "$out/environment.log"
