"""Static INT8 PTQ and paired COCO128 measurements for the YOLO11s ONNX export."""

import argparse
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from scripts.sg2002_model import STRIDES, decode, image_tensor


SEED = 42
CALIBRATION_IMAGES = 80
THREADS = 4
WARMUP = 20
REPEATS = 3
MIN_SCORE = 0.001
MAX_PREDICTIONS = 300
HEADS = [f"{kind}_{stride}" for kind in ("reg", "cls") for stride in STRIDES]


class CalibrationImages(CalibrationDataReader):
    def __init__(self, paths, input_name, size):
        self.paths, self.input_name, self.size = paths, input_name, size
        self.rewind()

    def rewind(self):
        self.pending = iter(self.paths)

    def get_next(self):
        path = next(self.pending, None)
        if path is not None:
            return {self.input_name: image_tensor(read_image(path), self.size)}
        return None


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def model_session(path, optimized=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    if optimized is not None:
        options.optimized_model_filepath = str(optimized)
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def model_input(session):
    info, = session.get_inputs()
    batch, channels, height, width = info.shape
    if (batch, channels) != (1, 3) or not isinstance(height, int) or height != width:
        raise ValueError("Expected fixed batch-one RGB input with square spatial dimensions")
    return info.name, height


def quantize(source, calibrated, quantized, paths):
    # Prepare one common graph for both sessions so graph preparation is not a confound.
    graph = onnx.load(source)
    opset = next(entry.version for entry in graph.opset_import if entry.domain == "")
    if opset < 13:
        graph = onnx.version_converter.convert_version(graph, 13)
    prepared = calibrated.with_name("source-opset13.onnx")
    onnx.save(graph, prepared)
    quant_pre_process(prepared, calibrated, skip_optimization=True, skip_symbolic_shape=True)
    input_name, size = model_input(model_session(calibrated))
    # MinMax uses image activations to estimate ranges. Conv weights get per-output-channel
    # scales. QDQ exposes the quantization boundaries and leaves other operators in float.
    quantize_static(
        calibrated, quantized, CalibrationImages(paths, input_name, size),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=True, calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        extra_options={
            "ActivationSymmetric": True, "WeightSymmetric": True,
            "CalibMaxIntermediateOutputs": 7,
        },
    )
    onnx.checker.check_model(str(quantized))


def to_image_coordinates(boxes, size, height, width):
    # Undo the exact zero padding and rounded resize used by the shared preprocessor.
    scale = size / max(height, width)
    resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
    boxes[:, [0, 2]] -= (size - resized_w) // 2
    boxes[:, [1, 3]] -= (size - resized_h) // 2
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * width / resized_w, 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * height / resized_h, 0, height)
    boxes[:, 2:] -= boxes[:, :2]
    return boxes


def image_labels(path, image_id, height, width, first_id):
    annotations = []
    for index, line in enumerate(path.read_text().splitlines(), first_id):
        category, x, y, w, h = line.split()
        x, y, w, h = map(float, (x, y, w, h))
        bbox = [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height]
        annotations.append({
            "id": index, "image_id": image_id, "category_id": int(category) + 1,
            "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
        })
    return annotations


def peak_resident_mib():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    if sys.platform.startswith("linux"):
        # VmHWM covers the current process image. ru_maxrss can retain the parent's
        # pre-exec peak, including memory used during calibration.
        status = Path("/proc/self/status").read_text()
        high_water_mark = next(line for line in status.splitlines() if line.startswith("VmHWM:"))
        return int(high_water_mark.split()[1]) / 2**10
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def measure(model, image_paths, label_dir, optimized):
    session = model_session(model, optimized)
    input_name, size = model_input(session)
    images, annotations, predictions, samples = [], [], [], []
    # Pre-decode identical images. The timed pipeline starts from a BGR frame in RAM.
    frames = [read_image(path) for path in image_paths]
    for index in range(WARMUP):
        frame = frames[index % len(frames)]
        tensors = session.run(HEADS, {input_name: image_tensor(frame, size)})
        decode(tensors, STRIDES, size, confidence=MIN_SCORE)
    for repeat in range(REPEATS):
        for index, (path, frame) in enumerate(zip(image_paths, frames, strict=True), 1):
            start = time.perf_counter()
            x = image_tensor(frame, size)
            forward = time.perf_counter()
            tensors = session.run(HEADS, {input_name: x})
            postprocess = time.perf_counter()
            detections = decode(tensors, STRIDES, size, confidence=MIN_SCORE)[:MAX_PREDICTIONS]
            finish = time.perf_counter()
            samples.append({
                "repeat": repeat, "image": path.name, "forward_ms": (postprocess - forward) * 1e3,
                "frame_to_detections_ms": (finish - start) * 1e3,
            })
            if repeat != 0:
                continue
            height, width = frame.shape[:2]
            images.append({"id": index, "height": height, "width": width, "file_name": path.name})
            annotations.extend(image_labels(label_dir / f"{path.stem}.txt", index, height,
                                            width, len(annotations) + 1))
            boxes = to_image_coordinates(detections[:, :4].copy(), size, height, width)
            for box, detection in zip(boxes, detections, strict=True):
                if min(box[2:]) > 0:
                    predictions.append({
                        "image_id": index, "category_id": int(detection[5]) + 1,
                        "score": float(detection[4]), "bbox": box.tolist(),
                    })
    peak = peak_resident_mib()
    ground_truth = COCO()
    ground_truth.dataset = {
        "info": {}, "images": images, "annotations": annotations,
        "categories": [{"id": class_id, "name": str(class_id)} for class_id in range(1, 81)],
    }
    with redirect_stdout(StringIO()):
        ground_truth.createIndex()
        if not predictions:
            raise ValueError("The detector returned no boxes over the entire evaluation split")
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(predictions), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    operations = [node.op_type for node in onnx.load(optimized).graph.node]
    metrics = {
        "bytes": model.stat().st_size, "peak_working_set_mib": peak,
        "quality_boxes": len(annotations), "map_50_95": float(evaluator.stats[0]),
        "map_50": float(evaluator.stats[1]), "map_small": float(evaluator.stats[3]),
        "native_integer_convs": sum(operation == "QLinearConv" for operation in operations),
        "frames_measured": len(samples),
    }
    for key in ("forward_ms", "frame_to_detections_ms"):
        values = [sample[key] for sample in samples]
        for percentile, value in zip((50, 95), np.percentile(values, [50, 95]), strict=True):
            metrics[f"{key}_p{percentile}"] = float(value)
    return {"metrics": metrics, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="FP32 YOLO11s with the six SG2002 heads")
    parser.add_argument("--coco128", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("fp32", "int8"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    paths = sorted((args.coco128 / "images/train2017").glob("*.jpg"))
    if len(paths) != 128:
        raise ValueError("Expected all 128 images from the standard COCO128 archive")
    random.Random(SEED).shuffle(paths)
    calibration, holdout = paths[:CALIBRATION_IMAGES], paths[CALIBRATION_IMAGES:]
    fp32, int8 = args.output / "fp32.onnx", args.output / "int8.onnx"
    if args.worker:
        print(json.dumps(measure(
            fp32 if args.worker == "fp32" else int8, holdout,
            args.coco128 / "labels/train2017", args.output / f"{args.worker}-optimized.onnx",
        )))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    quantize(args.onnx, fp32, int8, calibration)
    report = {
        "platform": platform.platform(), "cpu": platform.processor(),
        "python": platform.python_version(), "ort": ort.__version__, "onnx": onnx.__version__,
        "opencv": cv2.__version__, "numpy": np.__version__, "seed": SEED,
        "threads": THREADS, "warmup": WARMUP, "repeats": REPEATS,
        "input_size": model_input(model_session(fp32))[1],
        "calibration_images": [path.name for path in calibration],
        "evaluation_images": [path.name for path in holdout],
        "models": {},
    }
    samples = []
    # Isolate processes so one runtime instance cannot inflate the other's peak RSS.
    for kind in ("fp32", "int8"):
        entrypoint = ["-m", f"{__package__}.hw2_quantization"] if __package__ else [__file__]
        command = [sys.executable, *entrypoint, "--onnx", str(args.onnx), "--coco128",
                   str(args.coco128), "--output", str(args.output), "--worker", kind]
        result = json.loads(subprocess.check_output(command, text=True))
        report["models"][kind] = result["metrics"]
        samples.extend({"model": kind, **sample} for sample in result["samples"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "latency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
