"""Load Video (logic lite)：真實 ffmpeg／ffprobe 檢查無音訊影片，不啟動 ComfyUI。

預設使用 VHS 的替身（行為與真實 VHS 1.7.9 的延遲音訊相同：一讀取就失敗）。
設定 LOGIC_LITE_VHS_ROOT 指向 ComfyUI-VideoHelperSuite 的 checkout 可另外跑真實 VHS 的整合測試。
"""

from collections.abc import Mapping
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SILENT_ERROR = "VHS failed to extract audio from {file}: Output file does not contain any stream"


class RecordingProgressBar:
    def __init__(self, total):
        self.total = total

    def update_absolute(self, value, total=None):
        pass

    def update(self, value):
        pass


folders = ModuleType("folder_paths")
comfy_utils = ModuleType("comfy.utils")
comfy_utils.ProgressBar = RecordingProgressBar


def load_module(name, relative, extra=None):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"folder_paths": folders, "comfy.utils": comfy_utils, **(extra or {})}):
        spec.loader.exec_module(module)
    return module


node_module = load_module("logic_lite_load_video_test", "nodes/load_video.py")
io = load_module("logic_lite_video_mask_io_for_load_video_test", "nodes/video_mask_io.py")
PRORES, H264 = "[mask] ProRes 4444 (.mov)", "[no mask] H.264 (.mp4)"


class ExplodingAudio(Mapping):
    """與 VHS LazyAudioMap 相同：連到下游被讀取時才抽取，無音軌就失敗。"""

    def __init__(self, file):
        self.file = file
        self.touched = False

    def _fail(self):
        self.touched = True
        raise Exception(SILENT_ERROR.format(file=self.file))

    def __getitem__(self, key):
        self._fail()

    def __iter__(self):
        self._fail()

    def __len__(self):
        self._fail()


class FakeVHS:
    """VHS_LoadVideo 的替身；記錄收到的參數與回傳的音訊物件。"""

    calls = []
    last_audio = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"video": (["silent.mp4", "audio.mp4"],), "force_rate": ("FLOAT", {"default": 0}),
                         "frame_load_cap": ("INT", {"default": 0})},
            "optional": {"meta_batch": ("VHS_BatchManager",), "vae": ("VAE",),
                         "format": (["None", "AnimateDiff"], {"default": "AnimateDiff"})},
            "hidden": {"force_size": "STRING", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO")

    def load_video(self, **kwargs):
        type(self).calls.append(dict(kwargs))
        audio = ExplodingAudio(kwargs["video"])
        type(self).last_audio = audio
        return (torch.zeros(3, 24, 32, 3), 3, audio, {"source_fps": 8.0})


def synthetic_images(frames=3, height=24, width=32):
    return torch.rand(frames, height, width, 3)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = io.find_ffmpeg()
        cls.ffprobe = io.find_ffprobe(cls.ffmpeg)
        result = subprocess.run([cls.ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
        cls.encoders = {line.split()[1] for line in result.stdout.splitlines() if len(line.split()) > 2}

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="logic_lite_load_video_test_")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        (self.root / "input").mkdir()
        (self.root / "output").mkdir()
        (self.root / "temp").mkdir()
        folders.get_input_directory = lambda: str(self.root / "input")
        folders.get_output_directory = lambda: str(self.root / "output")
        folders.get_temp_directory = lambda: str(self.root / "temp")
        folders.get_annotated_filepath = lambda value: str(self.root / "input" / value.removesuffix(" [input]"))
        folders.exists_annotated_filepath = lambda value: (self.root / "input" / value).exists()
        FakeVHS.calls = []
        FakeVHS.last_audio = None
        core = ModuleType("nodes")
        core.NODE_CLASS_MAPPINGS = {"VHS_LoadVideo": FakeVHS}
        patcher = patch.dict(sys.modules, {"nodes": core})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.silent = self.make_video("silent.mp4", audio=False)
        self.audio = self.make_video("audio.mp4", audio=True)

    def make_video(self, name, audio):
        path = self.root / "input" / name
        command = [self.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=8"]
        if audio:
            command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]
        command += ["-t", "1", "-pix_fmt", "yuv420p"]
        command += ["-c:a", "aac", "-shortest"] if audio else ["-an"]
        subprocess.run([*command, str(path)], check=True)
        return path

    def run_node(self, name, **kwargs):
        return node_module.LoadVideoLogicLite().load_video(video=name, force_rate=0, frame_load_cap=0, **kwargs)

    def streams(self, path):
        result = subprocess.run([self.ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
                                capture_output=True, check=True)
        return [item["codec_type"] for item in json.loads(result.stdout)["streams"]]

    def combine(self, audio, format):
        if format == PRORES and "prores_ks" not in self.encoders:
            self.skipTest("本機 ffmpeg 缺少 prores_ks")
        result = io.VideoCombineWithMask().combine_video(
            synthetic_images(), frame_rate=8.0, format=format, audio=audio, mask_mode="ignore",
            mask=torch.ones(3, 24, 32) if format == PRORES else None)
        return Path(json.loads(result["result"][0])[0])


class LoadVideoLogicLiteTests(Fixture):
    def test_registration_and_outputs(self):
        node = node_module.LoadVideoLogicLite
        self.assertEqual(node_module.NODE_CLASS_MAPPINGS, {"LoadVideoLogicLite": node})
        self.assertEqual(node_module.NODE_DISPLAY_NAME_MAPPINGS, {"LoadVideoLogicLite": "Load Video (logic lite)"})
        self.assertNotIn("endman100", "".join(node_module.NODE_CLASS_MAPPINGS))
        self.assertEqual(node.RETURN_TYPES, ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO", "BOOLEAN"))
        self.assertEqual(node.RETURN_NAMES, ("IMAGE", "frame_count", "audio", "video_info", "has_audio"))
        self.assertEqual(node.FUNCTION, "load_video")
        self.assertEqual(node.CATEGORY, "video")

    def test_silent_video_returns_none_audio_without_touching_vhs_audio(self):
        image, frame_count, audio, info, has_audio = self.run_node("silent.mp4")
        self.assertIsNone(audio)
        self.assertIs(has_audio, False)
        self.assertEqual((tuple(image.shape), frame_count, info), ((3, 24, 32, 3), 3, {"source_fps": 8.0}))
        self.assertFalse(FakeVHS.last_audio.touched)
        # 對照：沒有這個節點時，連到下游一讀取就會像 joe 的圖一樣失敗。
        with self.assertRaisesRegex(Exception, "VHS failed to extract audio"):
            list(FakeVHS.last_audio)

    def test_video_with_audio_passes_the_vhs_audio_through(self):
        image, frame_count, audio, info, has_audio = self.run_node("audio.mp4")
        self.assertIs(has_audio, True)
        self.assertIs(audio, FakeVHS.last_audio)
        self.assertFalse(audio.touched)

    def test_ffmpeg_fallback_when_ffprobe_is_missing(self):
        with patch.object(node_module, "_find_ffprobe", return_value=None):
            self.assertIs(node_module.has_audio_stream(self.silent), False)
            self.assertIs(node_module.has_audio_stream(self.audio), True)
            self.assertIsNone(self.run_node("silent.mp4")[2])
            self.assertIs(self.run_node("audio.mp4")[4], True)

    def test_only_a_missing_audio_stream_is_tolerated(self):
        broken = self.root / "input" / "broken.mp4"
        broken.write_bytes(b"not a video" * 20)
        for finder in (node_module._find_ffprobe, lambda: None):
            with patch.object(node_module, "_find_ffprobe", finder):
                with self.assertRaises(RuntimeError):
                    node_module.has_audio_stream(broken)
                with self.assertRaises(RuntimeError):
                    self.run_node("broken.mp4")
                with self.assertRaises(FileNotFoundError):
                    node_module.has_audio_stream(self.root / "input" / "missing.mp4")
        self.assertEqual(FakeVHS.calls, [])

    def test_broken_ffprobe_is_an_error_not_silence(self):
        failing = self.root / "ffprobe-fail"
        failing.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
        failing.chmod(0o755)
        with patch.dict(os.environ, {"LOGIC_LITE_FFPROBE": str(failing)}):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.run_node("silent.mp4")

    def test_unsupported_inputs_are_not_forwarded_and_the_rest_is(self):
        self.run_node("audio.mp4", vae=object(), force_size="Disabled", format="AnimateDiff", unique_id="7")
        call, = FakeVHS.calls
        self.assertEqual(call, {"video": "audio.mp4", "force_rate": 0, "frame_load_cap": 0,
                                "format": "AnimateDiff", "unique_id": "7"})

    def test_input_types_follow_vhs_without_vae_or_force_size(self):
        spec = node_module.LoadVideoLogicLite.INPUT_TYPES()
        self.assertEqual(list(spec["required"]), ["video", "force_rate", "frame_load_cap"])
        self.assertEqual(list(spec["optional"]), ["meta_batch", "format"])
        self.assertEqual(spec["hidden"], {"unique_id": "UNIQUE_ID"})
        self.assertEqual(FakeVHS.INPUT_TYPES()["hidden"]["force_size"], "STRING")  # 替身本身沒被修改

    def test_without_vhs_the_node_is_listed_but_fails_clearly(self):
        with patch.dict(sys.modules, {"nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={})}):
            spec = node_module.LoadVideoLogicLite.INPUT_TYPES()
            self.assertEqual(spec["required"]["video"][0], ["audio.mp4", "silent.mp4"])
            self.assertIn("format", spec["optional"])
            with self.assertRaisesRegex(RuntimeError, "VideoHelperSuite"):
                self.run_node("silent.mp4")

    def test_broken_vhs_input_types_fall_back(self):
        class Broken(FakeVHS):
            @classmethod
            def INPUT_TYPES(cls):
                raise RuntimeError("boom")

        sys.modules["nodes"].NODE_CLASS_MAPPINGS["VHS_LoadVideo"] = Broken
        self.assertIn("video", node_module.LoadVideoLogicLite.INPUT_TYPES()["required"])

    def test_validate_inputs_and_is_changed(self):
        node = node_module.LoadVideoLogicLite
        self.assertIs(node.VALIDATE_INPUTS("silent.mp4"), True)
        self.assertEqual(node.VALIDATE_INPUTS("nope.mp4"), "Invalid video file: nope.mp4")
        first = node.IS_CHANGED("silent.mp4")
        self.assertEqual(first, node.IS_CHANGED("silent.mp4"))
        os.utime(self.silent, (1, 1))
        self.assertNotEqual(first, node.IS_CHANGED("silent.mp4"))

    def test_silent_loader_output_runs_through_video_combine_with_mask(self):
        for format in (PRORES, H264):
            with self.subTest(format=format):
                audio = self.run_node("silent.mp4")[2]
                self.assertIsNone(audio)
                self.assertEqual(self.streams(self.combine(audio, format)), ["video"])

    def test_loader_audio_is_muxed_by_video_combine_with_mask(self):
        # 替身的 audio 不能被讀取；用同一條件的真實波形驗證「有音訊」的下游行為沒有被破壞。
        audio = {"waveform": torch.zeros(1, 1, 8000), "sample_rate": 8000}
        for format in (PRORES, H264):
            with self.subTest(format=format):
                self.assertEqual(sorted(self.streams(self.combine(audio, format))), ["audio", "video"])


@unittest.skipUnless(os.environ.get("LOGIC_LITE_VHS_ROOT"), "設定 LOGIC_LITE_VHS_ROOT 才跑真實 VHS 整合測試")
class RealVHSIntegrationTests(Fixture):
    """沿用同一組影片，改用真實 VHS 的 LoadVideoUpload 驗證 joe 的失敗情境。"""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        root = Path(os.environ["LOGIC_LITE_VHS_ROOT"]) / "videohelpersuite"
        server = ModuleType("server")
        server.PromptServer = SimpleNamespace(instance=SimpleNamespace(prompt_queue=SimpleNamespace(), routes=SimpleNamespace()))
        server.web = None
        comfy = ModuleType("comfy")
        kd = ModuleType("comfy.k_diffusion")
        kd_utils = ModuleType("comfy.k_diffusion.utils")
        kd_utils.FolderOfImages = object
        comfy_utils.common_upscale = lambda *args, **kwargs: None
        core = ModuleType("nodes")
        core.NODE_CLASS_MAPPINGS = {}
        package = ModuleType("videohelpersuite")
        package.__path__ = [str(root)]
        cls._stubs = {"server": server, "comfy": comfy, "comfy.utils": comfy_utils, "comfy.k_diffusion": kd,
                      "comfy.k_diffusion.utils": kd_utils, "nodes": core, "folder_paths": folders,
                      "videohelpersuite": package}
        cls._patch = patch.dict(sys.modules, cls._stubs)
        cls._patch.start()
        cls.vhs = importlib.import_module("videohelpersuite.load_video_nodes")

    @classmethod
    def tearDownClass(cls):
        cls._patch.stop()
        for name in [name for name in sys.modules if name.startswith("videohelpersuite")]:
            del sys.modules[name]

    def setUp(self):
        super().setUp()
        sys.modules["nodes"].NODE_CLASS_MAPPINGS["VHS_LoadVideo"] = self.vhs.LoadVideoUpload
        self.vhs_kwargs = dict(force_rate=0, custom_width=0, custom_height=0, frame_load_cap=0,
                               skip_first_frames=0, select_every_nth=1, format="AnimateDiff")

    def run_node(self, name, **kwargs):
        return node_module.LoadVideoLogicLite().load_video(video=name, **{**self.vhs_kwargs, **kwargs})

    def test_real_vhs_fails_on_silent_video_but_the_node_does_not(self):
        raw = self.vhs.LoadVideoUpload().load_video(video="silent.mp4", **self.vhs_kwargs)
        with self.assertRaisesRegex(Exception, "VHS failed to extract audio"):
            list(raw[2])
        image, frame_count, audio, info, has_audio = self.run_node("silent.mp4")
        self.assertEqual((tuple(image.shape), frame_count, audio, has_audio), ((8, 48, 64, 3), 8, None, False))
        self.assertEqual(info["source_fps"], 8.0)

    def test_real_vhs_audio_is_kept_for_videos_with_audio(self):
        image, frame_count, audio, info, has_audio = self.run_node("audio.mp4")
        self.assertIs(has_audio, True)
        self.assertEqual(audio["sample_rate"], 44100)
        self.assertEqual(audio["waveform"].shape[:2], (1, 1))

    def test_real_vhs_input_types_drop_vae_and_force_size(self):
        spec = node_module.LoadVideoLogicLite.INPUT_TYPES()
        self.assertNotIn("vae", spec["optional"])
        self.assertNotIn("force_size", spec.get("hidden", {}))
        self.assertIn("meta_batch", spec["optional"])
        self.assertIn("format", spec["optional"])


if __name__ == "__main__":
    unittest.main()
