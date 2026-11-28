"""Load Video (logic lite)：包裝 VHS 的 Load Video (Upload)，並兼容沒有音訊軌的影片。

VHS 的 AUDIO 輸出是延遲抽取的 Mapping。ComfyUI 把輸出連到下游時會逐項讀取它，
此時沒有音訊軌的檔案會讓 ffmpeg 失敗，整張圖在 loader 就報錯。這個節點先用 ffprobe
確認音訊軌：沒有就回傳 audio=None、has_audio=False；有就原樣交出 VHS 的延遲音訊。
只有「沒有音訊軌」會被容忍，壞檔、缺檔、ffprobe 失敗一律照常報錯。
"""

from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import folder_paths


LOAD_ID = "LoadVideoLogicLite"
DISPLAY_NAME = "Load Video (logic lite)"
VHS_ID = "VHS_LoadVideo"
VIDEO_EXTENSIONS = ("webm", "mp4", "mkv", "gif", "mov")
# 這個節點不輸出 latent，也不接受已被 VHS 移除的 force_size。
_UNSUPPORTED_INPUTS = frozenset({"vae", "force_size"})
_AUDIO_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*: Audio:", re.MULTILINE)


def _strip_path(path):
    path = str(path).strip()
    if path.startswith('"'):
        path = path[1:]
    if path.endswith('"'):
        path = path[:-1]
    return path


def _vhs_class():
    """執行時才向 ComfyUI 查 VHS，避免依賴自訂節點的載入順序。"""
    core = sys.modules.get("nodes")
    mappings = getattr(core, "NODE_CLASS_MAPPINGS", None) or {}
    return mappings.get(VHS_ID)


def _find_ffmpeg():
    override = os.environ.get("LOGIC_LITE_FFMPEG")
    if override:
        found = shutil.which(override)
        if not found:
            raise RuntimeError("LOGIC_LITE_FFMPEG 指向不存在或不可執行的 ffmpeg")
        return found
    candidates = []
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        candidates.append(get_ffmpeg_exe())
    except (ImportError, RuntimeError, OSError):
        pass
    candidates.append(os.environ.get("VHS_FORCE_FFMPEG_PATH"))
    candidates.extend(getattr(module, "ffmpeg_path", None) for name, module in tuple(sys.modules.items())
                      if name.endswith("videohelpersuite.utils"))
    candidates.append(shutil.which("ffmpeg"))
    for candidate in candidates:
        found = shutil.which(candidate) if candidate else None
        if found:
            return found
    raise RuntimeError("找不到 ffmpeg；請安裝 ffmpeg，或設定 LOGIC_LITE_FFMPEG")


def _find_ffprobe():
    """ffprobe 不是必備：worker 映像只有 imageio-ffmpeg 的靜態 ffmpeg，沒有 ffprobe。"""
    override = os.environ.get("LOGIC_LITE_FFPROBE")
    if override:
        found = shutil.which(override)
        if not found:
            raise RuntimeError("LOGIC_LITE_FFPROBE 指向不存在或不可執行的 ffprobe")
        return found
    found = shutil.which("ffprobe")
    if found:
        return found
    try:
        companion = _find_ffmpeg()
    except RuntimeError:
        return None
    sibling = Path(companion).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    return shutil.which(str(sibling))


def _decode(data):
    return data.decode("utf-8", errors="replace")


def has_audio_stream(path):
    """回傳檔案是否含音訊軌。檔案壞掉或無法讀取時丟出錯誤，不當作「沒有音訊」。"""
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到影片檔案：{path}")
    ffprobe = _find_ffprobe()
    if ffprobe:
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a",
                                 "-show_entries", "stream=index", "-of", "csv=p=0", path], capture_output=True)
        if result.returncode:
            raise RuntimeError(f"ffprobe 無法讀取影片 {path}：{_decode(result.stderr).strip()}")
        return bool(_decode(result.stdout).strip())
    # 後備：只有 ffmpeg 時，`ffmpeg -i file` 會列出串流後以「沒有輸出檔」結束。
    result = subprocess.run([_find_ffmpeg(), "-hide_banner", "-i", path], capture_output=True)
    report = _decode(result.stderr)
    if "Input #0" not in report:
        raise RuntimeError(f"ffmpeg 無法讀取影片 {path}：{report.strip()}")
    return bool(_AUDIO_STREAM.search(report))


def _input_videos():
    directory = folder_paths.get_input_directory()
    files = []
    for name in os.listdir(directory):
        parts = name.split(".")
        if os.path.isfile(os.path.join(directory, name)) and len(parts) > 1 and parts[-1].lower() in VIDEO_EXTENSIONS:
            files.append(name)
    return sorted(files)


def _fallback_input_types():
    """VHS 不在時的輸入宣告，讓節點仍可在 UI 顯示；執行時會明確報錯。"""
    return {
        "required": {
            "video": (_input_videos(),),
            "force_rate": ("FLOAT", {"default": 0, "min": 0, "max": 60, "step": 1}),
            "custom_width": ("INT", {"default": 0, "min": 0, "max": 8192}),
            "custom_height": ("INT", {"default": 0, "min": 0, "max": 8192}),
            "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 2 ** 53 - 1, "step": 1}),
            "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": 2 ** 53 - 1, "step": 1}),
            "select_every_nth": ("INT", {"default": 1, "min": 1, "max": 2 ** 53 - 1, "step": 1}),
        },
        "optional": {"meta_batch": ("VHS_BatchManager",), "format": (["None", "AnimateDiff"], {"default": "AnimateDiff"})},
        "hidden": {"unique_id": "UNIQUE_ID"},
    }


class LoadVideoLogicLite:
    @classmethod
    def INPUT_TYPES(cls):
        vhs = _vhs_class()
        spec = None
        if vhs is not None:
            try:
                spec = vhs.INPUT_TYPES()
            except Exception:  # VHS 版本不相容時退回內建宣告，不要拖垮 /object_info
                spec = None
        if not spec:
            return _fallback_input_types()
        return {section: {name: value for name, value in inputs.items() if name not in _UNSUPPORTED_INPUTS}
                for section, inputs in spec.items()}

    CATEGORY = "video"
    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO", "BOOLEAN")
    RETURN_NAMES = ("IMAGE", "frame_count", "audio", "video_info", "has_audio")
    FUNCTION = "load_video"
    DESCRIPTION = ("包裝 VHS Load Video (Upload)。沒有音訊軌的影片回傳 audio=None、has_audio=False，"
                   "可直接接到 Video Combine；有音訊時行為與 VHS 相同。")

    def load_video(self, **kwargs):
        vhs = _vhs_class()
        if vhs is None:
            raise RuntimeError("Load Video (logic lite) 需要 ComfyUI-VideoHelperSuite（節點 VHS_LoadVideo）")
        for name in _UNSUPPORTED_INPUTS:
            kwargs.pop(name, None)
        path = folder_paths.get_annotated_filepath(_strip_path(kwargs["video"]))
        has_audio = has_audio_stream(path)
        image, frame_count, audio, video_info = vhs().load_video(**kwargs)
        if not has_audio:
            audio = None
        return (image, frame_count, audio, video_info, has_audio)

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        path = folder_paths.get_annotated_filepath(video)
        digest = sha256(path.encode())
        digest.update(str(os.path.getmtime(path)).encode())
        return digest.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        if not folder_paths.exists_annotated_filepath(video):
            return f"Invalid video file: {video}"
        return True


NODE_CLASS_MAPPINGS = {LOAD_ID: LoadVideoLogicLite}
NODE_DISPLAY_NAME_MAPPINGS = {LOAD_ID: DISPLAY_NAME}
