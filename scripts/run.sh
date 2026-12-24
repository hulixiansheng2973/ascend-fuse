#!/usr/bin/env bash
# Run from anywhere. Never overwrite a previous experiment.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mode=${1:-quick}
case "$mode" in
  full) flags=() ;;
  quick) flags=(--quick) ;;
  *) echo 'Usage: bash scripts/run.sh [quick|full] [new-output-directory]' >&2; exit 2 ;;
esac
run=${2:-runs/$(date -u +%Y%m%dT%H%M%SZ)-$mode}
mkdir -p "$(dirname "$run")"
mkdir "$run"
mkdir "$run/raw"
exec > >(tee "$run/pipeline.log") 2>&1
set -x
date -u -Iseconds
git rev-parse HEAD 2>/dev/null || echo 'See source hashes in release manifest'
manifest="$PWD/config/qwen3-0.6b.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$manifest")
bash scripts/environment.sh "$run/env"
python -u -m tests.test_aliasing --out "$run/raw"
python -u -m tests.test_numerics --out "$run/raw" "${flags[@]}"
python -u -m src.benchmark --out "$run/raw" "${flags[@]}"
if [[ "$mode" == full ]]; then
  python -u -m profiling.profile_ops --out "$run/traces"
  python -m profiling.analyze --out "$run/traces"
  for name in model confirm; do
    python -u -m src.model_bench --model "$MODEL_DIR" --out "$run/$name" \
      --warmup 50 --iters 200 --rounds 10 --request-warmup 2
  done
  python -u -m src.diagnostics --model "$MODEL_DIR" --settings "$run/confirm/settings.json" --out "$run/diagnostics"
  python -u -m src.inspect_logits --model "$MODEL_DIR" --out "$run/diagnostics"
  python scripts/audit.py "$run"
else
  python -u -m src.model_bench --model "$MODEL_DIR" --out "$run/check_model" \
    --warmup 5 --iters 10 --rounds 3 --tokens 4 --request-warmup 1
fi
date -u -Iseconds
echo "Completed: $run"
