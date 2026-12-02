from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from scripts.sg2002_model import decode, describe, export_model, read_cvimodel


class ModelTests(unittest.TestCase):
    def test_yolo11_export_has_six_heads_and_counts_every_convolution(self):
        from ultralytics import YOLO

        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "fixture.pt"
            exported = Path(directory) / "fixture.onnx"
            YOLO("yolo11n.yaml").save(weights)
            export_model(weights, exported, 64)
            graph = describe(exported)
        self.assertEqual(graph["output_shapes"]["reg_8"], (1, 64, 8, 8))
        self.assertEqual(graph["output_shapes"]["cls_32"], (1, 80, 2, 2))
        self.assertEqual(len(graph["output_shapes"]), 6)
        self.assertEqual(graph["conv_nodes_counted"], graph["conv_nodes_total"])

    def test_graph_counts_convolution_from_its_output_shape(self):
        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])
        y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 6, 6])
        w = helper.make_tensor("w", TensorProto.FLOAT, [2, 3, 3, 3], [0.0] * 54)
        graph = helper.make_graph([helper.make_node("Conv", ["images", "w"], ["output"])],
                                  "test", [x], [y], [w])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "fixture.onnx"
            onnx.save(helper.make_model(graph), model_path)
            result = describe(model_path)
        self.assertEqual(result["conv_macs"], 1944)
        self.assertEqual(result["conv_nodes_counted"], result["conv_nodes_total"])
        self.assertEqual(result["conv_weights_int8_bytes"], 54)

    def test_decoding_recovers_a_box_and_clips_at_the_image_edge(self):
        reg = np.full((1, 8, 1, 1), -50.0, dtype=np.float32)
        reg[:, 1::2] = 50.0
        cls = np.array([[[[-10.0]], [[2.0]]]], dtype=np.float32)
        detections = decode([reg, cls], (8,), 32, confidence=0.25)
        self.assertEqual(detections.shape, (1, 6))
        np.testing.assert_allclose(detections[0, :4], (0, 0, 12, 12))
        self.assertEqual(detections[0, 5], 1)

    def test_model_file_size_check_rejects_an_onnx_named_cvimodel(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "student.cvimodel"
            model_path.write_bytes(b"not a CVI model" * 10)
            with self.assertRaises(ValueError):
                read_cvimodel(model_path)
