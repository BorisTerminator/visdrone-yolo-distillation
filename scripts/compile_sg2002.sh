#!/usr/bin/env bash
# Run inside a Linux environment with Sophgo TPU-MLIR on PATH.
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: bash scripts/compile_sg2002.sh MODEL.onnx SIZE CALIBRATION_DIR OUTPUT.cvimodel" >&2
    exit 2
fi

model=$(realpath "$1")
size=$2
calibration=$(realpath "$3")
output=$(realpath -m "$4")
if [[ ! -f "$model" || ! -d "$calibration" || "$output" != *.cvimodel || ! "$size" =~ ^[1-9][0-9]*$ ]] || (( size % 32 != 0 ))
then
    echo 'Pass an ONNX file, its fixed input size, an image directory and an output path ending in .cvimodel.' >&2
    exit 2
fi

python - "$model" "$size" <<'PY'
import sys

import onnx

graph = onnx.load(sys.argv[1], load_external_data=False).graph
size = int(sys.argv[2])
expected = [[1, 3, size, size]]
actual = [[dim.dim_value for dim in tensor.type.tensor_type.shape.dim] for tensor in graph.input]
if actual != expected:
    sys.exit(f"ONNX input shape is {actual}. Expected {expected}; check SIZE or export a new graph.")
PY

for tool in model_transform.py run_calibration.py model_deploy.py; do
    command -v "$tool" >/dev/null || { echo "Missing TPU-MLIR command: $tool" >&2; exit 2; }
done

mkdir -p "$(dirname "$output")"
# Keep the compiler's intermediates next to the result for diagnosis and RAM inspection.
work=$(mktemp -d "$(dirname "$output")/tpu-mlir.XXXXXXXX")
echo "TPU-MLIR intermediates: $work"
cd "$work"
model_transform.py --model_name yolo11 --model_def "$model" \
    --input_shapes "[[1,3,$size,$size]]" --pixel_format rgb \
    --mean 0,0,0 --scale 0.003921568627,0.003921568627,0.003921568627 \
    --keep_aspect_ratio --pad_value 0 --pad_type center --mlir yolo11.mlir
run_calibration.py yolo11.mlir --dataset "$calibration" --input_num 100 -o yolo11.calibration
model_deploy.py --mlir yolo11.mlir --quantize INT8 --quant_input --quant_output \
    --calibration_table yolo11.calibration --processor cv181x --model yolo11.cvimodel
cp -- yolo11.cvimodel "$output"
