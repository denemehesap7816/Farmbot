from dataclasses import replace
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from farmbot.calibration import default_alfa2_profile, resolve_roi
from farmbot.capture import FrameCapture
from farmbot.input_ctrl import GuardedInputController, normalize_mouse_position
from farmbot.learning import export_learning, group_similar_frames
from farmbot.runner import BotRunner
from farmbot.safety import DryRunViolationError, SafetyBlockError
from farmbot.storage import FarmbotStorage
from farmbot.vision.detector import Detection, restore_client_coordinates
from farmbot.vision.device import HardwareCompatibilityManager, REPO_ROOT, resolve_model_path
from farmbot.vision.yolo_runtime import Letterbox, TorchModel, decode_onnx
from farmbot.window import Alfa2Window, WindowGeometry


class GeometryTests(unittest.TestCase):
    def test_reference_smaller_portrait_and_ultrawide_calibration(self):
        profile = default_alfa2_profile()
        roi = profile.rois["player_hp"]
        self.assertEqual(resolve_roi(roi, 1920, 1032), (59, 999, 154, 1008))
        self.assertEqual(resolve_roi(roi, 960, 516), (30, 500, 78, 504))
        for width, height in ((1280, 720), (3440, 1440), (1024, 768), (1080, 1920)):
            self.assertEqual(resolve_roi(profile.rois["bottom_hud"], width, height)[2:], (width, height))
            for x1, y1, x2, y2 in profile.resolved_exclusions(width, height):
                self.assertTrue(0 <= x1 < x2 <= width)
                self.assertTrue(0 <= y1 < y2 <= height)

    def test_local_override_round_trip_uses_calibrated_frame_scale(self):
        profile = default_alfa2_profile().apply_overrides({
            "coords": {"dx": -90, "dy": 150, "w": 55, "h": 14, "ref_w": 1280, "ref_h": 720},
        })
        roi = profile.rois["coords"]
        self.assertEqual(resolve_roi(roi, 1280, 720), (1190, 150, 1245, 164))
        self.assertEqual(resolve_roi(roi, 2560, 1440), (2380, 300, 2490, 328))

    def test_negative_desktop_coordinates(self):
        geom = WindowGeometry(7, -1920, -200, 1280, 720, 144, False, True, 3)
        self.assertEqual(geom.client_to_screen(100, 300), (-1820, 100))
        for x, y in ((-1920, -200), (-1820, 100), (2559, 1439)):
            nx, ny = normalize_mouse_position(x, y, -1920, -200, 4480, 1640)
            self.assertEqual((-1920 + nx * 4480 // 65536, -200 + ny * 1640 // 65536), (x, y))
        with self.assertRaises(SafetyBlockError):
            normalize_mouse_position(-1921, 0, -1920, -200, 4480, 1640)

    def test_capture_rejects_resize_move_or_dpi_change_during_grab(self):
        baseline = WindowGeometry(7, 10, 20, 640, 360, 96, False, True, 1)
        for changed in (replace(baseline, width=600), replace(baseline, dpi=144, monitor=2),
                        replace(baseline, client_x=-640), replace(baseline, foreground=False)):
            with self.subTest(changed=changed):
                current = iter((baseline, changed))
                window = Alfa2Window(_geom_provider=lambda: next(current))
                frame = np.zeros((360, 640, 3), dtype=np.uint8)
                self.assertIsNone(FrameCapture(window, target_fps=0, _grabber=lambda _g: frame).grab())

    def test_dry_run_still_blocks_left_click_and_movement(self):
        controller = GuardedInputController(Alfa2Window(), default_alfa2_profile(), None, dry_run=True)
        with self.assertRaises(DryRunViolationError):
            controller.click_client(500, 500, "left")
        with self.assertRaises(DryRunViolationError):
            controller.key_down("w")

    def test_hybrid_downscale_restores_box_and_click_in_client_pixels(self):
        source = Detection(box=(10, 30, 210, 130), click_point=(100, 90), source="yolo", label="Metin",
                           level=None, confidence=.9, score=.9, rule_priority=10, accepted=True,
                           reject_reason=None)
        restored = restore_client_coordinates(source, (1720, 720), (3440, 1440))
        self.assertEqual(restored.box, (20, 60, 420, 260))
        self.assertEqual(restored.click_point, (200, 180))
        geom = WindowGeometry(1, -3440, 0, 3440, 1440, 144, False, True)
        self.assertEqual(geom.client_to_screen(*restored.click_point), (-3240, 180))

    def test_normal_runner_pipeline_with_synthetic_capture(self):
        with tempfile.TemporaryDirectory() as temp, FarmbotStorage(Path(temp)) as storage:
            storage.update_machine_settings(profile="low")
            runner = BotRunner(storage.load_config(), storage, mode="test")
            geom = WindowGeometry(7, -1920, 50, 1280, 720, 144, False, False, 2)
            image = np.zeros((720, 1280, 3), np.uint8)
            runner.window._geom_provider = lambda: geom
            runner.capture._grabber = lambda _geom: image
            runner.ocr.enable_winocr = False
            try:
                payload = runner.run_once()
                self.assertEqual(payload["frame_bgr"].shape, image.shape)
                self.assertEqual(payload["geometry"], geom)
                self.assertEqual(payload["device"].mode, "opencv")
                self.assertEqual(payload["performance"].name, "low")
                self.assertEqual(payload["report"].state.value, "test_mode")
                runner.fsm.add_blacklist((500, 400), 0.0)
                geom = replace(geom, dpi=192, monitor=3)
                self.assertIsNone(runner.run_once()["report"])
                self.assertEqual(runner.fsm.blacklist_points(), [])
            finally:
                runner.stop()

    def test_letterbox_removes_padding_on_odd_aspect_ratios(self):
        for width, height in ((851, 379), (379, 851), (720, 720), (3840, 1600)):
            with self.subTest(width=width, height=height):
                image = np.zeros((height, width, 3), dtype=np.uint8)
                blob, transform = Letterbox.preprocess(image, 480)
                self.assertEqual(blob.shape, (1, 3, 480, 480))
                self.assertEqual(blob.dtype, np.float32)
                expected = (width // 3, height // 5, width // 2, height // 2)
                x1, y1, x2, y2 = expected
                sx, sy = transform.resized_width / width, transform.resized_height / height
                x1, x2 = (x1 * sx + transform.left, x2 * sx + transform.left)
                y1, y2 = (y1 * sy + transform.top, y2 * sy + transform.top)
                output = np.asarray([[[.5 * (x1 + x2)], [.5 * (y1 + y2)], [x2 - x1], [y2 - y1], [.98]]])
                boxes = decode_onnx(output, {0: "Metin"}, transform)
                self.assertEqual(boxes[0][0], expected)


class HardwareTests(unittest.TestCase):
    def test_auto_profiles_respond_to_latency_and_resources(self):
        manager = HardwareCompatibilityManager()
        manager.cores = 12
        manager.available_ram_mb = 8000
        self.assertEqual(manager._auto_profile(20).name, "high")
        self.assertEqual(manager._auto_profile(60).name, "balanced")
        self.assertEqual(manager._auto_profile(130).name, "low")
        self.assertEqual(manager._auto_profile(12, 400).name, "low")
        manager.available_ram_mb = 1024
        self.assertEqual(manager._auto_profile(12).name, "low")

    def test_runtime_failure_selects_next_verified_backend_once(self):
        manager = HardwareCompatibilityManager("low")
        image = np.zeros((256, 384, 3), dtype=np.uint8)
        attempts = []

        class Backend:
            free_vram_mb = total_vram_mb = 0
            path = REPO_ROOT / "models/metin_yolo_best.pt"
            adapter = "simulated"

            def __init__(self, name, fail_after):
                self.name, self.remaining = name, fail_after

            def predict(self, _image):
                self.remaining -= 1
                if self.remaining < 0:
                    raise RuntimeError("simulated failure")
                return [(self.name,)]

            def close(self):
                attempts.append(self.name)

        manager._weights = Backend.path
        manager._candidates = [("cuda:1", lambda _p, _s: Backend("cuda", 4)),
                               ("directml:0", lambda _p, _s: Backend("directml", 0)),
                               ("cpu", lambda _p, _s: Backend("cpu", 100))]
        with patch.object(manager, "_apply_threads"):
            manager._activate_next(image)
            self.assertEqual(manager.decision.yolo_device, "cuda:1")
            self.assertEqual(manager.predict(image), [("cpu",)])
            self.assertEqual(manager.decision.mode, "cpu")
            self.assertEqual(manager.predict(image), [("cpu",)])
        self.assertEqual(attempts, ["cuda", "directml"])
        self.assertEqual([row["status"] for row in manager.attempts],
                         ["ok", "runtime_failure", "failed", "ok"])
        manager.close()

    @unittest.skipUnless(os.environ.get("FARMBOT_TEST_MODEL"), "Run the real CPU model with FARMBOT_TEST_MODEL=1")
    def test_bundled_torch_checkpoint_cpu_inference(self):
        import torch

        torch.set_num_threads(2)
        model = TorchModel(REPO_ROOT / "models/metin_yolo_best.pt", 320, "cpu")
        try:
            frame = np.random.default_rng(3).integers(0, 256, (323, 753, 3), dtype=np.uint8)
            detections = model.predict(frame)
            self.assertIsInstance(detections, list)
            for (x1, y1, x2, y2), confidence, name in detections:
                self.assertTrue(0 <= x1 < x2 <= 753 and 0 <= y1 < y2 <= 323)
                self.assertGreaterEqual(confidence, .25)
                self.assertTrue(name)
        finally:
            model.close()

    @unittest.skipUnless(os.environ.get("FARMBOT_TEST_ONNX"), "Run ONNX CPU with FARMBOT_TEST_ONNX=1")
    def test_exported_yolo_shape_and_onnx_cpu_execution(self):
        import shutil

        import onnxruntime as ort
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.pt"
            shutil.copyfile(REPO_ROOT / "models/metin_yolo_best.pt", path)
            model = YOLO(str(path), task="detect")
            exported = model.export(format="onnx", imgsz=320, batch=1, device="cpu", opset=17,
                                    simplify=False, dynamic=False, nms=False, verbose=False)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(str(exported), sess_options=options, providers=["CPUExecutionProvider"])
            frame = np.random.default_rng(1).integers(0, 256, (540, 900, 3), dtype=np.uint8)
            blob, transform = Letterbox.preprocess(frame, 320)
            outputs = session.run(None, {session.get_inputs()[0].name: blob})
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].shape[1], 4 + len(model.names))
            self.assertIsInstance(decode_onnx(outputs[0], model.names, transform), list)


class PortableDataTests(unittest.TestCase):
    def test_similar_adjacent_frames_share_a_group(self):
        thumb = np.full((32, 48), 80, dtype=np.int16)
        fingerprints = {"a": (0, thumb), "b": (2**64 - 1, thumb + 8), "c": (0, thumb + 45)}
        names = {key: f"sample_20261219_1200{index * 10:02d}_000000_0001.png"
                 for index, key in enumerate(fingerprints)}
        self.assertEqual(group_similar_frames(fingerprints, names), [["a", "b"], ["c"]])

    def test_export_moves_models_dataset_and_sqlite_without_machine_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original, export = root / "original", root / "moved"
            with FarmbotStorage(original) as source:
                source.update_machine_settings(profile="low", calibration="1280x720@144")
                source.save_route("map1", "route", [(12, 34), (12, 35)])
                config = source.load_config()
                config.yolo_model_path = r"C:\Users\old\Farmbot\models\metin_yolo_best.pt"
                config.roi_overrides = {"coords": {"dx": -100}}
                source.save_config(config)
                self.assertEqual(resolve_model_path("C:/Users/old/Farmbot/models/metin_yolo_best.pt", original),
                                 REPO_ROOT / "models/metin_yolo_best.pt")
                source.dataset_dir.joinpath("sample.png").write_bytes(b"fixture")
                version = source.data_dir / "dataset_versions" / "old"
                version.mkdir(parents=True)
                (version / "data.yaml").write_text(json.dumps({"path": "C:/old", "train": "images/train"}))
                export_learning(source, export)
                self.assertEqual(source.load_machine_settings()["profile"], "low")
            with FarmbotStorage(export) as moved:
                self.assertEqual(moved.load_machine_settings(), {})
                config = moved.load_config()
                self.assertEqual(config.roi_overrides, {})
                self.assertEqual(resolve_model_path(config.yolo_model_path, export),
                                 export / "models/metin_yolo_best.pt")
                self.assertEqual(len(moved.list_routes("map1")), 1)
                self.assertEqual((moved.dataset_dir / "sample.png").read_bytes(), b"fixture")
                descriptor = json.loads((export / "dataset_versions/old/data.yaml").read_text())
                self.assertEqual(descriptor, {"train": "images/train"})


if __name__ == "__main__":
    unittest.main()
