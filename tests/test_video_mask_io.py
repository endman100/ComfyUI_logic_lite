"""以真實 CPU ffmpeg／OpenCV 檢查影片、alpha 與高精度序列，不啟動 ComfyUI。"""

import asyncio
from collections import UserDict
import importlib.util
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import torch


class RecordingProgressBar:
    def __init__(self, total):
        self.total = self.initial_total = total
        self.current = 0
        self.updates = []

    def update_absolute(self, value, total=None):
        if total is not None:
            self.total = total
        self.current = min(value, self.total)
        self.updates.append((self.current, self.total))

    def update(self, value):
        self.update_absolute(self.current + value)


ROOT = Path(__file__).resolve().parents[1]
folders = ModuleType("folder_paths")
utils = ModuleType("comfy.utils")
utils.ProgressBar = RecordingProgressBar
spec = importlib.util.spec_from_file_location("logic_lite_video_mask_io_test", ROOT / "nodes/video_mask_io.py")
io = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"folder_paths": folders, "comfy.utils": utils}):
    spec.loader.exec_module(io)

PRORES, XQ, VP9, PNG, EXR, H264, HEVC = io.FORMATS


def synthetic(frames=3, height=24, width=32):
    t, y, x = torch.meshgrid(torch.arange(frames), torch.arange(height), torch.arange(width), indexing="ij")
    images = torch.stack((0.15 + x / width * 0.5, 0.2 + y / height * 0.5, 0.3 + t / max(frames, 1) * 0.2), -1)
    alpha = ((x + y * width + t * 71) % 1009).float() / 1008
    return images.float(), alpha


class VideoMaskIOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise RuntimeError("I/O 測試必須使用 CPU-only PyTorch")
        torch.set_num_threads(1)
        cls.ffmpeg = io.find_ffmpeg()
        cls.ffprobe = io.find_ffprobe(cls.ffmpeg)
        result = subprocess.run([cls.ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
        cls.encoders = {line.split()[1] for line in result.stdout.splitlines() if len(line.split()) > 2}
        print(f"I/O CPU ffmpeg: {cls.ffmpeg}; ffprobe: {cls.ffprobe}", flush=True)

    def setUp(self):
        io._media.clear()
        self.scratch = tempfile.TemporaryDirectory(prefix="logic_lite_io_test_")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        for name in ("input", "output", "temp"):
            (self.root / name).mkdir()
        folders.get_input_directory = lambda: str(self.root / "input")
        folders.get_output_directory = lambda: str(self.root / "output")
        folders.get_temp_directory = lambda: str(self.root / "temp")
        folders.get_annotated_filepath = lambda value: str(self.root / "input" / value.removesuffix(" [input]"))

    def require_codec(self, name):
        if name not in self.encoders:
            self.skipTest(f"本機 ffmpeg 缺少 CPU encoder {name}")

    def save(self, images, alpha=None, format=PNG, **kwargs):
        result = io.VideoCombineWithMask().combine_video(images, mask=alpha, format=format, **kwargs)
        return json.loads(result["result"][0]), result["ui"]

    def load(self, path, **kwargs):
        return io.LoadVideoWithMask().load_video(str(path), **kwargs)["result"][:5]

    def media(self, ui):
        self.assertIn("mask_video_previews", ui)
        self.assertTrue(set(ui) <= {"mask_video_previews", "gifs"})
        item, = ui["mask_video_previews"]
        self.assertEqual(set(item) - {"source"}, {"preview", "raw"})
        self.assertRegex(item["preview"], r"^/logiclite/video-mask/[0-9a-f]{32}/preview$")
        if item["raw"] is not None:
            self.assertEqual(item["raw"], item["preview"].removesuffix("preview") + "raw")
        return item, io._media[item["preview"].split("/")[-2]][0]

    def test_media_ui_emits_vhs_style_gifs_for_output_and_temp_videos(self):
        output_dir = Path(folders.get_output_directory()) / "shots" / "take_abcd"
        temp_dir = Path(folders.get_temp_directory()) / "mask_video_xyz"
        output_dir.mkdir(parents=True)
        temp_dir.mkdir(parents=True)
        output_video = output_dir / "video.mov"
        temp_video = temp_dir / "video.webm"
        manifest = output_dir / "manifest.json"
        output_video.write_bytes(b"mov")
        temp_video.write_bytes(b"webm")
        manifest.write_text("{}", encoding="utf-8")
        preview = output_dir / "preview.webm"
        preview.write_bytes(b"preview")

        ui = io._media_ui(preview, [output_video, manifest])
        self.assertIn("mask_video_previews", ui)
        self.media(ui)
        self.assertEqual(ui["gifs"], [{
            "filename": "video.mov",
            "subfolder": "shots/take_abcd",
            "type": "output",
            "format": "video/quicktime",
            "fullpath": str(output_video.resolve()),
        }])

        ui_temp = io._media_ui(temp_video, [temp_video])
        self.assertEqual(ui_temp["gifs"], [{
            "filename": "video.webm",
            "subfolder": "mask_video_xyz",
            "type": "temp",
            "format": "video/webm",
            "fullpath": str(temp_video.resolve()),
        }])

        # PNG/EXR sequences have no video file in raw, so gifs stay omitted.
        frame = output_dir / "00000000.png"
        frame.write_bytes(b"png")
        ui_seq = io._media_ui(preview, [manifest, frame], archive_root=output_dir)
        self.assertNotIn("gifs", ui_seq)
        self.assertIn("mask_video_previews", ui_seq)

        ui_no_preview = io._media_ui(None, [output_video, manifest])
        item, = ui_no_preview["mask_video_previews"]
        self.assertIsNone(item["preview"])
        self.assertRegex(item["raw"], r"^/logiclite/video-mask/[0-9a-f]{32}/raw$")
        self.assertEqual(ui_no_preview["gifs"], ui["gifs"])

    def _require_hevc_alpha(self):
        self.require_codec("libx265")
        if not io.ffmpeg_supports_hevc_alpha(io.find_hevc_alpha_ffmpeg()):
            self.skipTest("目前 ffmpeg 的 libx265 不支援 yuva420p")

    def test_disable_preview_skips_preview_webm_but_keeps_gifs_and_raw_download(self):
        self._require_hevc_alpha()
        images, alpha = synthetic()
        with patch.object(io, "_write_preview", wraps=io._write_preview) as write_preview:
            paths, ui = self.save(images, alpha, format=HEVC, disable_preview=True)
        write_preview.assert_not_called()
        output = Path(paths[0])
        self.assertFalse(output.with_name("preview.webm").exists())
        self.assertEqual(ui["gifs"], [{
            "filename": "video.mov",
            "subfolder": output.parent.relative_to(self.root / "output").as_posix(),
            "type": "output",
            "format": "video/quicktime",
            "fullpath": str(output.resolve()),
        }])
        item, = ui["mask_video_previews"]
        self.assertIsNone(item["preview"])
        self.assertRegex(item["raw"], r"^/logiclite/video-mask/[0-9a-f]{32}/raw$")
        routes = web.RouteTableDef()
        io._register_media_route(routes)
        app = web.Application()
        app.add_routes(routes)

        async def check_routes():
            async with TestClient(TestServer(app)) as client:
                async with client.get(item["raw"]) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn('filename="video.mov"', response.headers["Content-Disposition"])
                    self.assertEqual(await response.read(), output.read_bytes())
                async with client.get(item["raw"].removesuffix("raw") + "preview") as response:
                    self.assertEqual(response.status, 404)

        asyncio.run(check_routes())

    def test_disable_preview_false_still_writes_preview(self):
        self._require_hevc_alpha()
        self.require_codec("libvpx-vp9")
        images, alpha = synthetic()
        with patch.object(io, "_write_preview", wraps=io._write_preview) as write_preview:
            paths, ui = self.save(images, alpha, format=HEVC, disable_preview=False)
        write_preview.assert_called_once()
        self.media(ui)
        self.assertTrue(Path(paths[0]).with_name("preview.webm").is_file())
        self.assertEqual(ui["gifs"][0]["filename"], "video.mov")

    def roundtrip(self, format, rgb_tolerance, alpha_tolerance):

        images, alpha = synthetic()
        paths, ui = self.save(images, alpha, format=format)
        rgb, mask, count, fps, info = self.load(paths[0], missing_alpha="error")
        self.assertEqual(count, 3)
        self.assertEqual(fps, 24)
        self.assertTrue(json.loads(info)["has_alpha"])
        self.assertEqual(rgb.dtype, torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(rgb.device.type, "cpu")
        rgb_error, alpha_error = (rgb - images).abs().max().item(), (mask - alpha).abs().max().item()
        print(f"{format}: RGB max={rgb_error:.9g}; alpha max={alpha_error:.9g}", flush=True)
        self.assertLessEqual(rgb_error, rgb_tolerance)
        self.assertLessEqual(alpha_error, alpha_tolerance)
        _, preview = self.media(ui)
        self.assertTrue(preview.is_file())
        expected = Path(paths[0]) if format == VP9 else Path(paths[-1]).with_name("preview.webm")
        self.assertEqual(preview, expected)
        stream = io._probe(preview, self.ffmpeg)
        self.assertEqual(stream["codec_name"], "vp9")
        self.assertTrue(stream["has_alpha"])
        return paths, rgb, mask

    def test_roundtrip_prores_4444(self):
        self.require_codec("prores_ks")
        paths, _, _ = self.roundtrip(PRORES, 0.012, 0.002)
        self.assertEqual(io._probe(paths[0], self.ffmpeg)["profile"], "4444")

    def test_combine_reports_one_progress_bar_for_video_mask_and_preview(self):
        self.require_codec("prores_ks")
        self.require_codec("libvpx-vp9")
        self.require_codec("png")
        progress = RecordingProgressBar(16)
        with patch.object(io, "ProgressBar", return_value=progress) as construct:
            self.save(*synthetic(), format=PRORES, frame_rate=12, loop_count=1, save_mask_sequence=True)
        # 6 video frames, 6 companion mask frames, 3 preview frames, and finalization.
        construct.assert_called_once_with(16)
        self.assertEqual(progress.updates, [(3, 16), (6, 16), (9, 16), (12, 16), (15, 16), (16, 16)])

    def test_load_reports_progress_for_each_selected_video_frame(self):
        self.require_codec("libvpx-vp9")
        paths, _ = self.save(*synthetic(frames=7), format=VP9, frame_rate=12)
        progress = RecordingProgressBar(4)
        with patch.object(io, "ProgressBar", return_value=progress) as construct:
            self.load(paths[0], skip_first_frames=1, select_every_nth=2, frame_load_cap=3)
        construct.assert_called_once_with(4)
        self.assertEqual(progress.updates, [(1, 4), (2, 4), (3, 4), (4, 4)])

    def test_load_reports_progress_when_reading_sequence_frames(self):
        self.require_codec("png")
        self.require_codec("libvpx-vp9")
        paths, _ = self.save(*synthetic(frames=6), format=PNG)
        progress = RecordingProgressBar(4)
        with patch.object(io, "ProgressBar", return_value=progress) as construct:
            self.load(paths[0], skip_first_frames=1, select_every_nth=2, frame_load_cap=2)
        # The loader reads the first frame for metadata and then the two selected frames.
        construct.assert_called_once_with(4)
        self.assertEqual(progress.updates, [(1, 4), (2, 4), (3, 4), (4, 4)])

    def test_roundtrip_prores_4444_xq(self):
        self.require_codec("prores_ks")
        paths, _, _ = self.roundtrip(XQ, 0.012, 0.002)
        self.assertEqual(io._probe(paths[0], self.ffmpeg)["profile"], "XQ")

    def test_prores_requests_rgba16_to_12bit_without_forced_color_conversion(self):
        self.require_codec("prores_ks")
        import numpy as np
        images, alpha = synthetic()
        for format in (PRORES, XQ):
            with patch.object(io.subprocess, "Popen", wraps=subprocess.Popen) as popen:
                paths, _ = self.save(images, alpha, format=format, bit_depth="12")
            command = popen.call_args_list[0].args[0]
            self.assertEqual(command[command.index("-pixel_format") + 1], "rgba64le")
            self.assertEqual(command[command.index("-pix_fmt") + 1], "yuva444p12le")
            self.assertEqual(command[command.index("-alpha_bits") + 1], "16")
            for option in ("-vf", "-colorspace", "-color_primaries", "-color_trc"):
                self.assertNotIn(option, command)
            metadata = json.loads(Path(paths[-1]).read_text())
            self.assertEqual(metadata["bit_depth"], "12")
            # 另外以 warning 等級重跑同一參數，記錄本機是否自動回退；不假設所有版本都只支援 10-bit。
            command = command.copy()
            command[command.index("-v") + 1] = "warning"
            command[-1] = str(Path(paths[0]).with_name("negotiation.mov"))
            raw = np.rint(np.concatenate((images.numpy(), alpha.numpy()[..., None]), -1) * 65535).astype("<u2")
            result = subprocess.run(command, input=raw.tobytes(), capture_output=True, check=True)
            print(f"{format} requested rgba64le -> yuva444p12le; encoder: "
                  + (result.stderr.decode().strip() or "無像素格式回退警告"), flush=True)
            self.assertEqual(io._probe(paths[0], self.ffmpeg)["pix_fmt"], "yuva444p12le")

    def test_sequence_uses_opencv_unchanged_without_ffmpeg_decode(self):
        import cv2
        images, alpha = synthetic()
        for format, codec in ((PNG, "png"), (EXR, "exr")):
            self.require_codec(codec)
            paths, _ = self.save(images, alpha, format=format)
            with (patch.object(io, "_probe", side_effect=AssertionError("序列不可呼叫 ffprobe")),
                  patch.object(io, "_decode", side_effect=AssertionError("序列不可走 ffmpeg 解碼")),
                  patch.object(cv2, "imread", wraps=cv2.imread) as imread):
                rgb, mask, _, _, info = self.load(paths[0])
            self.assertEqual(imread.call_count, 3)
            self.assertTrue(all(call.args[1] == cv2.IMREAD_UNCHANGED for call in imread.call_args_list))
            self.assertEqual(os.environ["OPENCV_IO_ENABLE_OPENEXR"], "1")
            self.assertEqual(json.loads(info)["decoder"], "opencv_imread_unchanged")
            tolerance = 0 if format == EXR else 0.5 / 65535 + 1e-7
            torch.testing.assert_close(rgb, images, atol=tolerance, rtol=0)
            torch.testing.assert_close(mask, alpha, atol=tolerance, rtol=0)

    def test_sequence_missing_opencv_fails_without_fallback(self):
        self.require_codec("png")
        images, alpha = synthetic()
        paths, _ = self.save(images, alpha)
        with (patch.dict(sys.modules, {"cv2": None}),
              patch.object(io, "_decode", side_effect=AssertionError("不可回退 ffmpeg"))):
            with self.assertRaisesRegex(RuntimeError, "需要 OpenCV"):
                self.load(paths[0])

    def test_sequence_mask_is_alpha_without_inversion(self):
        self.require_codec("png")
        self.require_codec("exr")
        images, _ = synthetic()
        alpha = torch.tensor([0., 0.25, 1.]).view(3, 1, 1).expand(3, 24, 32)
        for format in (PNG, EXR):
            paths, _ = self.save(images, alpha, format=format)
            _, actual, *_ = self.load(paths[0], missing_alpha="error")
            torch.testing.assert_close(actual, alpha, atol=0.5 / 65535 + 1e-7, rtol=0)
            self.assertEqual(actual[0, 0, 0].item(), 0)
            self.assertEqual(actual[-1, 0, 0].item(), 1)

    def test_sequence_rate_skip_stride_and_cap(self):
        self.require_codec("png")
        import cv2
        images = torch.full((6, 24, 32, 3), 0.4)
        alpha = torch.arange(6).float().view(6, 1, 1).expand(6, 24, 32) / 8
        paths, _ = self.save(images, alpha)
        _, actual, count, fps, _ = self.load(paths[0], sequence_fps=12, force_rate=6)
        self.assertEqual((count, fps), (3, 6))
        torch.testing.assert_close(actual[:, 0, 0], torch.tensor([1., 3., 5.]) / 8, atol=0.5 / 65535 + 1e-7, rtol=0)
        _, actual, count, fps, _ = self.load(paths[0], sequence_fps=12, force_rate=6,
                                          skip_first_frames=1, select_every_nth=2, frame_load_cap=1)
        self.assertEqual((count, fps), (1, 3))
        self.assertAlmostEqual(actual[0, 0, 0].item(), 3 / 8, delta=0.5 / 65535 + 1e-7)
        with patch.object(cv2, "imread", wraps=cv2.imread) as imread:
            _, _, count, fps, _ = self.load(paths[0], sequence_fps=12, force_rate=24)
        self.assertEqual((count, fps), (12, 24))
        self.assertEqual(imread.call_count, 6)

    def test_roundtrip_vp9_alpha(self):
        self.require_codec("libvpx-vp9")
        paths, _, _ = self.roundtrip(VP9, 0.04, 1 / 255 + 0.0001)
        self.assertFalse(Path(paths[0]).with_name("preview.webm").exists())

    def test_hevc_alpha_preflight_rejects_unsupported_ffmpeg(self):
        candidates = [Path("/usr/bin/ffmpeg"), Path(r"C:\Windows\System32\ffmpeg.exe")]
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            candidates.append(Path(get_ffmpeg_exe()))
        except (ImportError, RuntimeError, OSError):
            pass
        which = shutil.which("ffmpeg")
        if which:
            candidates.append(Path(which))
        ffmpeg = next((str(path) for path in candidates
                       if path.is_file() and not io.ffmpeg_supports_hevc_alpha(str(path))), None)
        if ffmpeg is None:
            self.skipTest("沒有缺少 yuva420p 的 ffmpeg 可驗證前置檢查")
        with patch.dict(os.environ, {"LOGIC_LITE_FFMPEG": ffmpeg}, clear=False):
            io._HEVC_ALPHA_SUPPORT.clear()
            with self.assertRaisesRegex(RuntimeError, "yuva420p"):
                io.find_hevc_alpha_ffmpeg()
            images, alpha = synthetic()
            with self.assertRaisesRegex(RuntimeError, "yuva420p"):
                self.save(images, alpha, format=HEVC)

    def test_roundtrip_hevc_alpha(self):
        self.require_codec("libx265")
        ffmpeg = io.find_hevc_alpha_ffmpeg()
        if not io.ffmpeg_supports_hevc_alpha(ffmpeg):
            self.skipTest("目前 ffmpeg 的 libx265 不支援 yuva420p")
        images, alpha = synthetic()
        paths, ui = self.save(images, alpha, format=HEVC)
        self.media(ui)
        probe = subprocess.run(
            [self.ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", paths[0]],
            capture_output=True, text=True, check=True,
        )
        info = json.loads(probe.stdout)
        video = next(stream for stream in info["streams"] if stream.get("codec_type") == "video")
        self.assertEqual(video.get("codec_name"), "hevc")
        self.assertEqual(video.get("codec_tag_string"), "hvc1")
        self.assertTrue(Path(paths[0]).with_name("preview.webm").exists())
        # ffprobe 常把 HEVC alpha 回報成 yuv420p；改用支援 alpha 的 ffmpeg 解回 RGBA 檢查。
        raw = Path(paths[0]).with_name("decoded.rgba")
        height, width = images.shape[1:3]
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", paths[0], "-pix_fmt", "rgba", "-f", "rawvideo", str(raw)],
            check=True,
        )
        decoded = torch.from_numpy(np.fromfile(raw, dtype=np.uint8).reshape(len(images), height, width, 4).astype("float32") / 255)
        rgb_error = (decoded[..., :3] - images).abs().max().item()
        alpha_error = (decoded[..., 3] - alpha).abs().max().item()
        inverted = (decoded[..., 3] - (1 - alpha)).abs().max().item()
        self.assertLessEqual(rgb_error, 0.08)
        self.assertLessEqual(alpha_error, 1 / 255 + 0.02)
        self.assertGreater(inverted, alpha_error)

    def test_roundtrip_png16(self):
        self.require_codec("png")
        self.roundtrip(PNG, 0.5 / 65535 + 1e-7, 0.5 / 65535 + 1e-7)

    def test_roundtrip_exr_float(self):
        self.require_codec("exr")
        self.roundtrip(EXR, 0, 0)

    def test_png16_retains_all_uint16_codes_and_beats_8bit_baseline(self):
        self.require_codec("png")
        codes = torch.arange(3 * 24 * 32 * 3, dtype=torch.float32).reshape(3, 24, 32, 3) * 7
        images = codes / 65535
        alpha = (codes[..., 0] + 1) / 65535
        paths, _ = self.save(images, alpha)
        rgb, mask, *_ = self.load(paths[0])
        self.assertTrue(torch.equal(rgb, images))
        self.assertTrue(torch.equal(mask, alpha))
        self.assertGreater((images - (images * 255).round() / 255).abs().max().item(), 0.001)

    def test_exr_preserves_float32_hdr_negative_and_alpha_exactly(self):
        self.require_codec("exr")
        images, alpha = synthetic()
        images = images * 19.12345 - 4.23456
        alpha = alpha * 0.9333333 + 0.01234567
        paths, _ = self.save(images, alpha, format=EXR)
        rgb, mask, *_ = self.load(paths[0])
        self.assertTrue(torch.equal(rgb, images))
        self.assertTrue(torch.equal(mask, alpha))
        self.assertLess(rgb.min().item(), 0)
        self.assertGreater(rgb.max().item(), 1)

    def test_exr_half_matches_rounded_float16(self):
        self.require_codec("exr")
        images, alpha = synthetic()
        images = images * 4.12345 - 0.73333
        paths, _ = self.save(images, alpha, format=EXR, bit_depth="half")
        rgb, mask, *_ = self.load(paths[0])
        self.assertTrue(torch.equal(rgb, images.half().float()))
        self.assertTrue(torch.equal(mask, alpha.half().float()))

    def test_rgb_and_grayscale_exr_without_alpha_keep_float_range(self):
        self.require_codec("exr")
        import numpy as np
        for grayscale in (False, True):
            images, _ = synthetic(frames=1)
            images = images * 21.12345 - 5.33333
            if grayscale:
                images = images[..., :1].expand(-1, -1, -1, 3).clone()
                raw = np.ascontiguousarray(images.numpy()[..., 0], dtype="<f4")
                pixel_format = "grayf32le"
            else:
                raw = np.ascontiguousarray(images.numpy()[..., [1, 2, 0]].transpose(0, 3, 1, 2), dtype="<f4")
                pixel_format = "gbrpf32le"
            source = self.root / "input" / f"source_{grayscale}.exr"
            subprocess.run([self.ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", pixel_format,
                            "-s", "32x24", "-i", "pipe:0", "-c:v", "exr", "-format", "float",
                            "-threads", "2", "-frames:v", "1", str(source)], input=raw.tobytes(), check=True)
            rgb, mask, *_ = self.load(source)
            self.assertTrue(torch.equal(rgb, images))
            self.assertTrue(torch.equal(mask, torch.ones_like(mask)))
            with self.assertRaisesRegex(ValueError, "missing_alpha"):
                self.load(source, missing_alpha="error")

    def test_exr_half_overflow_is_explicit(self):
        self.require_codec("exr")
        images, alpha = synthetic()
        with self.assertRaisesRegex(ValueError, "float16"):
            self.save(images * 200000, alpha, format=EXR, bit_depth="half")

    def test_prores_has_more_than_256_alpha_levels(self):
        self.require_codec("prores_ks")
        alpha = torch.arange(1024).reshape(1, 32, 32).float() / 1023
        images = alpha.unsqueeze(-1).expand(-1, -1, -1, 3)
        paths, _ = self.save(images, alpha, format=XQ)
        _, decoded, *_ = self.load(paths[0])
        self.assertGreater(decoded.unique().numel(), 256)
        paths8, _ = self.save((images * 255).round() / 255, (alpha * 255).round() / 255, format=XQ)
        _, baseline, *_ = self.load(paths8[0])
        high_error = (decoded - alpha).square().mean().item()
        low_error = (baseline - alpha).square().mean().item()
        self.assertLess(high_error, low_error)

    def test_missing_alpha_ones_or_error(self):
        self.require_codec("libx264")
        images, _ = synthetic()
        paths, _ = self.save(images, format=H264)
        _, alpha, *_ = self.load(paths[0], missing_alpha="ones")
        self.assertTrue(torch.equal(alpha, torch.ones_like(alpha)))
        with self.assertRaisesRegex(ValueError, "missing_alpha"):
            self.load(paths[0], missing_alpha="error")

    def test_nonalpha_mask_mode_error_separate_and_ignore(self):
        self.require_codec("libx264")
        self.require_codec("png")
        images, alpha = synthetic()
        with self.assertRaisesRegex(ValueError, "mask_mode"):
            self.save(images, alpha, format=H264)
        for mode in ("separate_png", "ignore"):
            paths, ui = self.save(images, alpha, format=H264, mask_mode=mode)
            self.assertTrue(self.media(ui)[1].is_file())
            self.assertEqual(len(paths), 3 if mode == "separate_png" else 2)
            if mode == "separate_png":
                _, mask, *_ = self.load(paths[1], missing_alpha="error")
                torch.testing.assert_close(mask, alpha, atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_always_save_mask_even_for_alpha_video_or_ignore_mode(self):
        self.require_codec("libvpx-vp9")
        self.require_codec("libx264")
        self.require_codec("png")
        images, alpha = synthetic()
        for format in (VP9, H264):
            paths, _ = self.save(images, alpha, format=format, mask_mode="ignore", save_mask_sequence=True)
            self.assertEqual(len(paths), 3)
            _, result, *_ = self.load(paths[1], missing_alpha="error")
            torch.testing.assert_close(result, alpha, atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_skip_stride_and_cap_on_short_video(self):
        self.require_codec("prores_ks")
        images = torch.ones(8, 24, 32, 3) * 0.4
        alpha = torch.arange(8).float().view(8, 1, 1).expand(8, 24, 32) / 8
        paths, _ = self.save(images, alpha, format=PRORES, frame_rate=12)
        _, mask, count, fps, _ = self.load(paths[0], skip_first_frames=1, select_every_nth=2, frame_load_cap=3)
        self.assertEqual(count, 3)
        self.assertEqual(fps, 6)
        torch.testing.assert_close(mask[:, 0, 0], torch.tensor([1., 3., 5.]) / 8, atol=0.002, rtol=0)

    def test_force_rate_changes_frame_count_and_reported_fps(self):
        self.require_codec("libvpx-vp9")
        images, alpha = synthetic(frames=6)
        paths, _ = self.save(images, alpha, format=VP9, frame_rate=12)
        _, _, count, fps, _ = self.load(paths[0], force_rate=6)
        self.assertEqual((count, fps), (3, 6))

    def test_video_rotation_metadata_keeps_pixels_and_correct_dimensions(self):
        self.require_codec("libx264")
        images, _ = synthetic()
        paths, _ = self.save(images, format=H264)
        rotated = self.root / "input" / "rotated.mp4"
        subprocess.run([self.ffmpeg, "-v", "error", "-display_rotation", "90", "-i", paths[0],
                        "-c", "copy", str(rotated)], check=True)
        baseline, *_ = self.load(paths[0])
        actual, _, _, _, info = self.load(rotated)
        self.assertEqual(actual.shape, (3, 32, 24, 3))
        self.assertEqual(json.loads(info)["source_rotation"], 90)
        self.assertTrue(torch.equal(actual, torch.rot90(baseline, 1, dims=(1, 2))))

    def test_sequence_directory_first_frame_and_patterns(self):
        self.require_codec("png")
        images, alpha = synthetic(frames=4)
        paths, _ = self.save(images, alpha)
        directory = Path(paths[0]).parent
        for source in (directory, paths[0], directory / "########.png", directory / "*.png"):
            rgb, _, count, fps, _ = self.load(source, sequence_fps=15)
            self.assertEqual((count, fps), (4, 15))
            torch.testing.assert_close(rgb, images, atol=0.5 / 65535 + 1e-7, rtol=0)
        rgb, _, count, *_ = self.load(directory / "00000002.png")
        self.assertEqual(count, 2)
        torch.testing.assert_close(rgb, images[2:], atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_sequence_natural_order_and_gaps(self):
        self.require_codec("png")
        images, alpha = synthetic()
        paths, _ = self.save(images, alpha)
        directory = Path(paths[0]).parent
        for index, number in enumerate((1, 2, 10)):
            (directory / f"{index:08d}.png").rename(directory / f"frame{number}.png")
        rgb, *_ = self.load(directory)
        torch.testing.assert_close(rgb, images, atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_mixed_sequence_dimensions_or_precision_fail_before_decode(self):
        for format, codec in ((PNG, "png"), (EXR, "exr")):
            self.require_codec(codec)
            images, alpha = synthetic(frames=2)
            paths, _ = self.save(images, alpha, format=format)
            small, _ = self.save(images[:1, :12], alpha[:1, :12], format=format)
            import shutil
            extension = Path(paths[0]).suffix
            shutil.copyfile(Path(small[0]).parent / f"00000000{extension}",
                            Path(paths[0]).parent / f"00000001{extension}")
            with self.assertRaisesRegex(ValueError, "相同尺寸、位元深度與通道"):
                self.load(paths[0])
        images, alpha = synthetic(frames=2)
        full, _ = self.save(images, alpha, format=EXR)
        half, _ = self.save(images[:1], alpha[:1], format=EXR, bit_depth="half")
        shutil.copyfile(Path(half[0]).parent / "00000000.exr", Path(full[0]).parent / "00000001.exr")
        with self.assertRaisesRegex(ValueError, "位元深度"):
            self.load(full[0])

    def test_unicode_and_apostrophes_in_sequence_path(self):
        self.require_codec("png")
        images, alpha = synthetic()
        paths, _ = self.save(images, alpha, filename_prefix="測試/joe's take")
        rgb, *_ = self.load(paths[0])
        torch.testing.assert_close(rgb, images, atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_size_options_and_float_resize_preserve_hdr_range(self):
        self.require_codec("exr")
        images, alpha = synthetic()
        paths, _ = self.save(images * 20 - 5, alpha, format=EXR)
        rgb, mask, _, _, info = self.load(paths[0], custom_width=16)
        self.assertEqual(rgb.shape, (3, 12, 16, 3))
        self.assertEqual(mask.shape, (3, 12, 16))
        self.assertEqual(json.loads(info)["height"], 12)
        self.assertLess(rgb.min().item(), 0)
        self.assertGreater(rgb.max().item(), 1)

    def test_single_mask_is_written_as_alpha_for_every_frame(self):
        import numpy as np
        images, alpha = synthetic()
        static = alpha[0]
        for mask in (static, static.unsqueeze(0), static[None, ..., None]):
            with self.subTest(shape=tuple(mask.shape)):
                with (patch.object(io, "_BUFFER_BYTES", 2 * 24 * 32 * 4 * 4),
                      patch.object(io, "_write_preview"),
                      patch.object(io.subprocess, "Popen") as popen):
                    process = popen.return_value
                    process.wait.return_value = process.poll.return_value = 0
                    self.save(images, mask, format=PRORES)
                writes = process.stdin.write.call_args_list
                self.assertEqual(len(writes), 2)
                raw = b"".join(call.args[0] for call in writes)
                rgba = np.frombuffer(raw, dtype="<u2").reshape(3, 24, 32, 4)
                expected = np.rint(static.numpy() * 65535).astype("<u2")
                np.testing.assert_array_equal(rgba[..., 3], np.broadcast_to(expected, (3, 24, 32)))

    def test_shape_validation_rejects_spatial_and_non_singleton_frame_mismatches(self):
        images, _ = synthetic()
        for shape in ((0, 24, 32), (2, 24, 32), (3, 23, 32), (1, 24, 31), (1, 1, 32)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "mask.*images="):
                self.save(images, torch.ones(shape))
        with self.assertRaisesRegex(ValueError, "images"):
            self.save(torch.empty(0, 24, 32, 3))

    def test_rgba_alpha_and_explicit_mask_override(self):
        self.require_codec("png")
        images, alpha = synthetic()
        rgba = torch.cat((images, alpha.unsqueeze(-1)), -1)
        for supplied, expected in ((None, alpha), (1 - alpha, 1 - alpha)):
            paths, _ = self.save(rgba, supplied)
            _, actual, *_ = self.load(paths[0])
            torch.testing.assert_close(actual, expected, atol=0.5 / 65535 + 1e-7, rtol=0)
        with self.assertRaisesRegex(ValueError, "mask_mode"):
            self.save(rgba, format=H264)

    def test_loop_count_temp_output_and_manifest(self):
        self.require_codec("png")
        images, alpha = synthetic()
        paths, ui = self.save(images, alpha, loop_count=1, save_output=False, filename_prefix="shots/take")
        rgb, _, count, *_ = self.load(paths[0])
        self.assertEqual(count, 6)
        torch.testing.assert_close(rgb, images.repeat(2, 1, 1, 1), atol=0.5 / 65535 + 1e-7, rtol=0)
        self.assertTrue(self.media(ui)[1].is_relative_to(self.root / "temp"))
        self.assertTrue(Path(paths[0]).is_relative_to(self.root / "temp"))
        self.assertEqual(json.loads(Path(paths[-1]).read_text())["frame_count"], 6)

    def test_pingpong_preserves_image_and_mask_order_ignores_sequence_audio(self):
        self.require_codec("png")
        self.require_codec("libvpx-vp9")
        images, alpha = synthetic(frames=4)
        order = [0, 1, 2, 3, 2, 1] * 2
        audio = {"waveform": torch.zeros(1, 1, 4800), "sample_rate": 48000}
        paths, ui = self.save(images, alpha, pingpong=True, loop_count=1, frame_rate=12,
                              audio=audio, save_mask_sequence=True)
        rgb, masks, count, _, _ = self.load(paths[0])
        self.assertEqual(count, len(order))
        torch.testing.assert_close(rgb, images[order], atol=0.5 / 65535 + 1e-7, rtol=0)
        torch.testing.assert_close(masks, alpha[order], atol=0.5 / 65535 + 1e-7, rtol=0)
        _, separate_masks, *_ = self.load(paths[1])
        torch.testing.assert_close(separate_masks, masks)
        item, preview = self.media(ui)
        self.assertFalse(item["source"]["has_audio"])
        self.assertIsNone(io._probe(preview, self.ffmpeg)["audio"])

    def test_combine_muxes_audio_with_correct_codecs_timing_and_preview(self):
        images, alpha = synthetic(frames=4)
        for format, encoder, codec, duration in ((H264, "libx264", "aac", 0.2),
                                                 (PRORES, "prores_ks", "pcm_s16le", 1.25),
                                                 (VP9, "libvpx-vp9", "opus", 1.25)):
            with self.subTest(format=format):
                for required in (encoder, "libvpx-vp9", "libopus", "aac" if format == H264 else encoder):
                    self.require_codec(required)
                sample_rate = 48000
                tone = torch.sin(torch.arange(round(duration * sample_rate)) * (2 * math.pi * 440 / sample_rate)) / 2
                audio = UserDict(waveform=torch.stack((tone, -tone)).unsqueeze(0), sample_rate=sample_rate)
                paths, ui = self.save(images, alpha, format=format, frame_rate=12, pingpong=True, loop_count=1,
                                      audio=audio, mask_mode="ignore", crf=24)
                info = io._probe(paths[0], self.ffmpeg)
                self.assertEqual(io._video_load_estimate(info, 0, 0, 1, 0), 12)
                self.assertAlmostEqual(info["duration_seconds"], 1.0, delta=0.03)
                self.assertEqual(info["audio"]["codec_name"], codec)
                muxed = io._load_audio(Path(paths[0]), info["audio"], 0, 2, self.ffmpeg)["waveform"]
                self.assertEqual(muxed.shape[:2], (1, 2))
                self.assertAlmostEqual(muxed.shape[-1] / sample_rate, 1.0, delta=0.03)
                self.assertGreater(muxed[..., :4000].abs().mean().item(), 0.1)
                if duration < 1:
                    self.assertLess(muxed[..., 24000:].abs().max().item(), 0.001)
                item, preview = self.media(ui)
                self.assertTrue(item["source"]["has_audio"])
                preview_info = io._probe(preview, self.ffmpeg)
                self.assertTrue(preview_info["has_alpha"])
                self.assertEqual(preview_info["audio"]["codec_name"], "opus")
                self.assertAlmostEqual(preview_info["duration_seconds"], 1.0 if format == VP9 else 0.5, delta=0.03)

    def test_combine_validates_audio_and_h264_quality(self):
        images, _ = synthetic()
        with self.assertRaisesRegex(ValueError, "waveform"):
            self.save(images, format=PRORES, audio={"waveform": torch.zeros(2, 1, 4), "sample_rate": 48000})
        with self.assertRaisesRegex(ValueError, "crf"):
            self.save(images, format=H264, crf=52)

    def test_output_prefix_and_depth_validation(self):
        images, alpha = synthetic()
        for prefix in ("../escape", "/absolute", "bad%03d", "C:\\bad", ""):
            with self.assertRaisesRegex(ValueError, "filename_prefix"):
                self.save(images, alpha, filename_prefix=prefix)
        for format, depth in ((PRORES, "16"), (PNG, "8"), (VP9, "10"), (EXR, "16")):
            with self.assertRaisesRegex(ValueError, "bit_depth"):
                self.save(images, alpha, format=format, bit_depth=depth)
        with self.assertRaisesRegex(ValueError, "偶數"):
            self.save(images[:, :, :-1], format=H264)

    def test_missing_tools_and_explicit_override(self):
        with patch.dict(os.environ, {"LOGIC_LITE_FFMPEG": "/nonexistent/ffmpeg"}):
            with self.assertRaisesRegex(RuntimeError, "LOGIC_LITE_FFMPEG"):
                io.find_ffmpeg()
        with patch.dict(os.environ, {"LOGIC_LITE_FFMPEG": self.ffmpeg}):
            self.assertEqual(io.find_ffmpeg(), self.ffmpeg)
        with patch.dict(os.environ, {"LOGIC_LITE_FFPROBE": "/nonexistent/ffprobe"}):
            with self.assertRaisesRegex(RuntimeError, "LOGIC_LITE_FFPROBE"):
                io.find_ffprobe(self.ffmpeg)

    def test_pipe_failure_returns_ffmpeg_error(self):
        self.require_codec("png")
        images, alpha = synthetic(frames=32, height=64, width=64)
        destination = self.root / "does_not_exist" / "frame%08d.png"
        with self.assertRaisesRegex(RuntimeError, "ffmpeg 編碼失敗"):
            io._encode(destination, "png", "16", images, alpha, 24, 1, self.ffmpeg)

    def test_empty_selection_and_invalid_options(self):
        self.require_codec("png")
        images, alpha = synthetic()
        paths, _ = self.save(images, alpha)
        with self.assertRaisesRegex(ValueError, "沒有影格"):
            self.load(paths[0], skip_first_frames=10)
        for options in ({"force_rate": -1}, {"frame_load_cap": -1}, {"select_every_nth": 0}, {"missing_alpha": "bad"}):
            with self.assertRaises(ValueError):
                self.load(paths[0], **options)

    def test_streaming_is_bounded_to_chunks(self):
        self.require_codec("png")
        images, alpha = synthetic(frames=7)
        with patch.object(io, "_BUFFER_BYTES", 24 * 32 * 4 * 4 * 2):
            chunks = list(io._rgba_chunks(images, alpha, repetitions=1))
            self.assertEqual([len(chunk) for chunk in chunks], [2, 2, 2, 1])
            paths, _ = self.save(images, alpha)
            rgb, *_ = self.load(paths[0])
        torch.testing.assert_close(rgb, images, atol=0.5 / 65535 + 1e-7, rtol=0)

    def test_preview_caps_size_rate_and_duration_and_keeps_broadcast_alpha(self):
        images = torch.full((3, 241, 641, 3), 0.4)
        alpha = torch.full((1, 241, 641), 0.25)
        paths, ui = self.save(images, alpha, format=PRORES, frame_rate=15)
        _, preview = self.media(ui)
        self.assertEqual(preview, Path(paths[0]).with_name("preview.webm"))
        stream = io._probe(preview, self.ffmpeg)
        self.assertEqual((stream["width"], stream["height"]), (480, 180))
        _, masks, count, _, _ = self.load(preview)
        self.assertEqual(count, 3)
        torch.testing.assert_close(masks, torch.full_like(masks, 0.25), atol=0.02, rtol=0)

        long_preview = self.root / "long.webm"
        io._write_preview(long_preview, torch.zeros((540, 8, 8, 3)), None, 60, self.ffmpeg)
        _, _, count, fps, _ = self.load(long_preview)
        self.assertEqual((count, fps), (120, 15))

    def test_load_transcodes_prores_and_reuses_alpha_webm(self):
        images, alpha = synthetic()
        for format in (PRORES, VP9):
            with self.subTest(format=format):
                paths, _ = self.save(images, alpha, format=format)
                input_file = self.root / "input" / Path(paths[0]).name
                input_file.write_bytes(Path(paths[0]).read_bytes())
                with patch.object(io, "_write_preview", wraps=io._write_preview) as write_preview:
                    result = io.LoadVideoWithMask().load_video(input_file.name)
                item, preview = self.media(result["ui"])
                self.assertIsNotNone(item["raw"])
                self.assertEqual(result["result"][2], len(images))
                if format == VP9:
                    write_preview.assert_not_called()
                    self.assertEqual(preview, input_file)
                else:
                    write_preview.assert_called_once()
                    self.assertTrue(preview.is_relative_to(self.root / "temp"))
                    stream = io._probe(preview, self.ffmpeg)
                    self.assertEqual(stream["codec_name"], "vp9")
                    self.assertTrue(stream["has_alpha"])

    def test_load_dropdown_validation_and_change_detection_for_sequence(self):
        input_dir = self.root / "input"
        group = input_dir / "sequence"
        group.mkdir()
        file = group / "0001.png"
        file.write_bytes(b"header does not need to be decoded for validation")
        (input_dir / "clip.MOV").touch()
        (input_dir / "notes.txt").touch()
        loader = io.LoadVideoWithMask
        self.assertEqual(loader.INPUT_TYPES()["required"]["video"][0], ["", "clip.MOV", "sequence"])
        self.assertTrue(loader.VALIDATE_INPUTS("sequence"))
        self.assertTrue(loader.VALIDATE_INPUTS("", source_path=str(file)))
        self.assertIn("找不到 video", loader.VALIDATE_INPUTS("absent.mp4"))
        before = loader.IS_CHANGED("sequence")
        self.assertEqual(loader.IS_CHANGED("sequence"), before)
        file.write_bytes(b"changed file")
        self.assertNotEqual(loader.IS_CHANGED("sequence"), before)
        before = loader.IS_CHANGED("sequence")
        (group / "0002.png").touch()
        self.assertNotEqual(loader.IS_CHANGED("sequence"), before)

    def test_live_vp9_preview_obeys_selection_and_excludes_outside_input(self):
        self.require_codec("libvpx-vp9")
        paths, _ = self.save(*synthetic(frames=12), format=VP9, frame_rate=12)
        input_file = self.root / "input" / "source.webm"
        input_file.write_bytes(Path(paths[0]).read_bytes())
        routes = web.RouteTableDef()
        io._register_media_route(routes)
        app = web.Application()
        app.add_routes(routes)

        async def check_preview():
            async with TestClient(TestServer(app)) as client:
                route = io._MEDIA_ROUTE + "/load-preview"
                async with client.post(route, json={"video": paths[0]}) as response:
                    self.assertEqual(response.status, 403)
                async with client.post(route, json={"video": input_file.name, "skip_first_frames": 1,
                                                    "select_every_nth": 2, "force_rate": 6, "frame_load_cap": 2}) as response:
                    self.assertEqual(response.status, 200, await response.text())
                    _, preview = self.media(await response.json())
                    self.assertNotEqual(preview, input_file)
                    self.assertEqual(self.load(preview)[2:4], (2, 3))
        asyncio.run(check_preview())
        result = io.LoadVideoWithMask().load_video(input_file.name, skip_first_frames=1, frame_load_cap=2)
        _, preview = self.media(result["ui"])
        self.assertNotEqual(preview, input_file)
        self.assertEqual(self.load(preview)[2], 2)

    def test_load_audio_is_trimmed_to_the_selected_video_timeline(self):
        self.require_codec("libx264")
        self.require_codec("aac")
        self.require_codec("libvpx-vp9")
        self.require_codec("libopus")
        path = self.root / "input" / "audio.mp4"
        subprocess.run([self.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=size=32x24:rate=12:duration=2",
                        "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=2", "-c:v", "libx264",
                        "-c:a", "aac", str(path)], check=True)
        loaded = io.LoadVideoWithMask().load_video(path.name, skip_first_frames=6, frame_load_cap=3)
        results = loaded["result"]
        self.assertEqual(results[2:4], (3, 12))
        metadata = json.loads(results[4])
        self.assertTrue(metadata["has_audio"])
        self.assertEqual((metadata["source_width"], metadata["source_height"], metadata["source_frame_count"]), (32, 24, 24))
        self.assertEqual((metadata["source_duration"], metadata["loaded_duration"]), (2.0, 0.25))
        audio = results[5]
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(audio["waveform"].shape, (1, 1, 12000))
        live = io.LoadVideoWithMask().load_video(path.name, skip_first_frames=6, frame_load_cap=3,
                                                _preview_only=True)
        for ui in (loaded["ui"], live):
            item, preview = self.media(ui)
            self.assertEqual(item["source"], {"width": 32, "height": 24, "fps": 12, "frames": 24,
                                             "has_audio": True})
            info = io._probe(preview, self.ffmpeg)
            self.assertEqual(info["codec_name"], "vp9")
            self.assertTrue(info["has_alpha"])
            self.assertEqual(info["audio"]["codec_name"], "opus")
            self.assertAlmostEqual(info["duration_seconds"], 0.25, delta=0.03)

    def test_media_route_serves_exact_files_and_sequence_zip(self):
        images, alpha = synthetic()
        paths, ui = self.save(images, alpha, format=PRORES)
        file_item, preview = self.media(ui)
        sequence_paths, ui = self.save(images, alpha, format=PNG, save_mask_sequence=True)
        sequence_item, _ = self.media(ui)
        sequence_directory = Path(sequence_paths[-1]).parent
        (sequence_directory / "unrelated.txt").write_text("private")
        loaded = io.LoadVideoWithMask().load_video(str(sequence_directory / "frames"))
        loaded_item, _ = self.media(loaded["ui"])
        routes = web.RouteTableDef()
        io._register_media_route(routes)
        app = web.Application()
        app.add_routes(routes)

        async def check_routes():
            async with TestClient(TestServer(app)) as client:
                async with client.get(file_item["preview"], headers={"Range": "bytes=0-15"}) as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.content_type, "video/webm")
                    self.assertEqual(await response.read(), preview.read_bytes()[:16])
                async with client.get(file_item["raw"]) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn('filename="video.mov"', response.headers["Content-Disposition"])
                    self.assertEqual(await response.read(), Path(paths[0]).read_bytes())
                for url, root, expected in (
                    (sequence_item["raw"], sequence_directory,
                     {"manifest.json", *(f"{part}/{frame:08}.png" for part in ("frames", "mask") for frame in range(3))}),
                    (loaded_item["raw"], sequence_directory / "frames", {f"{frame:08}.png" for frame in range(3)}),
                ):
                    async with client.get(url) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.content_type, "application/zip")
                        self.assertIn(".zip", response.headers["Content-Disposition"])
                        with ZipFile(BytesIO(await response.read())) as archive:
                            self.assertEqual(set(archive.namelist()), expected)
                            for name in expected:
                                self.assertEqual(archive.read(name), (root / name).read_bytes())
                async with client.get(f"{io._MEDIA_ROUTE}/{'0' * 32}/raw?path={paths[0]}") as response:
                    self.assertEqual(response.status, 404)

        asyncio.run(check_routes())

    def test_external_load_gets_a_local_preview_without_a_raw_route(self):
        external = self.root / "external.webm"
        paths, _ = self.save(*synthetic(), format=VP9)
        external.write_bytes(Path(paths[0]).read_bytes())
        result = io.LoadVideoWithMask().load_video(str(external))
        item, preview = self.media(result["ui"])
        self.assertIsNone(item["raw"])
        self.assertTrue(preview.is_relative_to(self.root / "temp"))


class VideoIORegistrationTests(unittest.TestCase):
    def test_package_maps_two_independent_nodes_without_vhs(self):
        from test_mask_registration import load_package
        package = load_package()
        self.assertEqual({key: value.__name__ for key, value in package._VIDEO_IO_CLASS.items()},
                         {io.LOAD_ID: "LoadVideoWithMask", io.SAVE_ID: "VideoCombineWithMask"})
        for key in (io.LOAD_ID, io.SAVE_ID):
            node = package.NODE_CLASS_MAPPINGS[key]
            self.assertEqual(node.CATEGORY, "video/mask")
            self.assertIsInstance(node.INPUT_TYPES(), dict)
            self.assertTrue(callable(getattr(node, node.FUNCTION)))
        formats = io.VideoCombineWithMask.INPUT_TYPES()["required"]["format"][0]
        self.assertEqual(sum(name.startswith("[mask]") for name in formats), 6)
        self.assertEqual(sum(name.startswith("[no mask]") for name in formats), 1)


if __name__ == "__main__":
    unittest.main()
