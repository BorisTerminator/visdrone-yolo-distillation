"""Export and check fixed-shape YOLO11 detection models for the SG2002."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import statistics
import sys
import time
from types import MethodType

import cv2
import numpy as np
import onnx
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference


MIB = 1024 ** 2
PROFILE = Path(__file__).resolve().parents[1] / "configs" / "sg2002.json"
STRIDES = (8, 16, 32)


def split_head(self, features):
    # TDL's YOLOv8-compatible decoder expects raw NCHW DFL and class logits.
    boxes = tuple(branch(feature) for branch, feature in zip(self.cv2, features, strict=True))
    scores = tuple(branch(feature) for branch, feature in zip(self.cv3, features, strict=True))
    return boxes + scores


def export_model(weights, output, size):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import Detect

    torch.set_num_threads(2)
    detector = YOLO(str(weights)).model.float().eval()
    head = detector.model[-1]
    if type(head) is not Detect or head.end2end or tuple(head.stride.tolist()) != STRIDES:
        raise ValueError("Expected a standard YOLO11 detection head with strides 8, 16 and 32")
    detector.fuse(verbose=False)
    head.forward = MethodType(split_head, head)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = [f"{kind}_{stride}" for kind in ("reg", "cls") for stride in STRIDES]
    with torch.no_grad():
        torch.onnx.export(detector, torch.zeros((1, 3, size, size)), str(output),
                          input_names=["images"], output_names=names, opset_version=11,
                          dynamo=False)
    onnx.checker.check_model(str(output))


def describe(path):
    graph = SymbolicShapeInference.infer_shapes(onnx.load(path), auto_merge=True).graph
    tensors = list(graph.input) + list(graph.value_info) + list(graph.output)
    shapes = {tensor.name: tuple(dim.dim_value for dim in tensor.type.tensor_type.shape.dim)
              for tensor in tensors}
    weights = {tensor.name: math.prod(tensor.dims) for tensor in graph.initializer}
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    counted = [node for node in convolutions if node.input[1] in weights
               and len(shapes.get(node.output[0], ())) == 4 and all(shapes[node.output[0]])]
    conv_weights = {node.input[1] for node in convolutions} & weights.keys()
    return {
        "onnx_file_bytes": path.stat().st_size,
        "input_shapes": {tensor.name: shapes[tensor.name] for tensor in graph.input},
        "output_shapes": {tensor.name: shapes[tensor.name] for tensor in graph.output},
        "conv_macs": sum(weights[node.input[1]] * math.prod(shapes[node.output[0]][2:])
                         * shapes[node.output[0]][0] for node in counted),
        "conv_nodes_counted": len(counted),
        "conv_nodes_total": len(convolutions),
        "conv_weights_int8_bytes": sum(weights[name] for name in conv_weights),
        "largest_4d_tensor_int8_bytes": max((math.prod(shape) for shape in shapes.values()
                                          if len(shape) == 4), default=0),
    }


def read_cvimodel(path):
    with path.open("rb") as handle:
        header = handle.read(64)
    if not header.startswith(b"CviModel") or b"cv181x" not in header:
        raise ValueError(f"Expected a CVIMODEL for cv181x: {path}")
    return path.stat().st_size


def decode(outputs, strides, size, confidence=0.25):
    predictions = []
    if len(outputs) != 2 * len(strides):
        raise ValueError("Expected one box and one class tensor per stride")
    for stride, reg, cls in zip(strides, outputs[:len(strides)], outputs[len(strides):], strict=True):
        _, channels, height, width = reg.shape
        if reg.shape[0] != 1 or channels % 4 or channels < 8 or cls.shape[0] != 1 or cls.shape[2:] != (height, width):
            raise ValueError("Expected batch-one NCHW box distributions and matching class grids")
        class_ids = cls[0].argmax(axis=0)
        top_logits = cls[0].max(axis=0)
        scores = 1 / (1 + np.exp(-np.clip(top_logits, -80, 80)))
        row, col = np.where(scores >= confidence)
        bins = channels // 4
        logits = reg[0][:, row, col].reshape(4, bins, -1)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        distances = (probabilities * np.arange(bins)[None, :, None]).sum(axis=1) / probabilities.sum(axis=1)
        left, top, right, bottom = distances
        boxes = np.stack((col + 0.5 - left, row + 0.5 - top,
                          col + 0.5 + right, row + 0.5 + bottom), axis=1)
        predictions.append(np.column_stack((np.clip(boxes * stride, 0, size),
                                            scores[row, col], class_ids[row, col])))
    candidates = np.concatenate(predictions)
    if len(candidates) == 0:
        return candidates
    xywh = candidates[:, :4].copy()
    xywh[:, 2:] -= xywh[:, :2]
    # The array contains only boxes meeting the requested score threshold already.
    keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), candidates[:, 4].tolist(),
                                    candidates[:, 5].astype(int).tolist(), 0.0, 0.45)
    return candidates[np.asarray(keep, dtype=int).reshape(-1)]


def image_tensor(image, size):
    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized[:, :, ::-1]
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def probe(path, image_path, iterations):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    info = session.get_inputs()[0]
    shape = info.shape
    if len(shape) != 4 or shape[:2] != [1, 3] or not isinstance(shape[2], int) or shape[2] != shape[3]:
        raise ValueError("Expected a fixed square 1x3xHxW input")
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")
    output_names = [f"{kind}_{stride}" for kind in ("reg", "cls") for stride in STRIDES]
    end_to_end = []
    inference = []
    for index in range(iterations + 3):
        start = time.perf_counter()
        inputs = image_tensor(image, shape[2])
        forward = time.perf_counter()
        outputs = session.run(output_names, {info.name: inputs})
        decoded_at = time.perf_counter()
        detections = decode(outputs, STRIDES, shape[2])
        finish = time.perf_counter()
        if index >= 3:
            inference.append((decoded_at - forward) * 1000)
            end_to_end.append((finish - start) * 1000)
    return {
        "runtime": "ONNX Runtime CPU, 2 threads, FP32",
        "input_image": str(image_path),
        "iterations": iterations,
        "forward_p50_ms": statistics.median(inference),
        "pipeline_p50_ms": statistics.median(end_to_end),
        "pipeline_p95_ms": float(np.percentile(end_to_end, 95)),
        "detections_xyxy_score_class_model_space": detections.tolist(),
    }


def main():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path, help="existing graph or output path with --weights")
    parser.add_argument("--weights", type=Path, help="export a local trained .pt checkpoint")
    parser.add_argument("--size", type=int, default=profile["first_input_size"])
    parser.add_argument("--image", type=Path, help="run a CPU smoke/latency test on this image")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--cvimodel", type=Path, help="measure an already-compiled cv181x artifact")
    args = parser.parse_args()
    if args.size < 32 or args.size % 32 or args.iterations < 1:
        parser.error("--size must be a positive multiple of 32 and --iterations must be positive")
    try:
        if args.weights:
            if not args.weights.is_file():
                raise ValueError(f"Weights file does not exist: {args.weights}")
            with redirect_stdout(sys.stderr):
                export_model(args.weights, args.onnx, args.size)
        result = {"target": profile, "graph": describe(args.onnx)}
        if args.cvimodel:
            byte_count = read_cvimodel(args.cvimodel)
            result["cvimodel"] = {"path": str(args.cvimodel.resolve()), "bytes": byte_count,
                                  "correspondence_to_onnx": "supplied by caller",
                                  "within_file_size_goal": byte_count <= profile["cvimodel_goal_mib"] * MIB}
        if args.image:
            result["host_probe"] = probe(args.onnx, args.image, args.iterations)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
