"""Video Info (logic lite): unpack Load Video (logic lite) video_info into numeric fields."""

from collections.abc import Mapping


INFO_ID = "VideoInfoLogicLite"
DISPLAY_NAME = "Video Info (logic lite)"
# Keep this socket type identical to Load Video (logic lite)'s video_info output
# so the two nodes can be wired together directly.
_VIDEO_INFO_TYPE = "VHS_VIDEOINFO"

_OUTPUT_KEYS = (
    "source_fps",
    "source_frame_count",
    "source_duration",
    "source_width",
    "source_height",
    "loaded_fps",
    "loaded_frame_count",
    "loaded_duration",
    "loaded_width",
    "loaded_height",
)
_OUTPUT_TYPES = ("FLOAT", "INT", "FLOAT", "INT", "INT", "FLOAT", "INT", "FLOAT", "INT", "INT")


def _as_number(value, kind):
    if value is None:
        return 0 if kind == "INT" else 0.0
    return int(value) if kind == "INT" else float(value)


class VideoInfoLogicLite:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_info": (_VIDEO_INFO_TYPE,)}}

    CATEGORY = "video"
    RETURN_TYPES = _OUTPUT_TYPES
    RETURN_NAMES = _OUTPUT_KEYS
    FUNCTION = "get_video_info"
    DESCRIPTION = (
        "把 Load Video (logic lite) 的 video_info 拆成來源與載入後的 fps、幀數、時長與寬高。"
    )

    def get_video_info(self, video_info):
        info = video_info if isinstance(video_info, Mapping) else {}
        return tuple(
            _as_number(info.get(name), kind)
            for name, kind in zip(_OUTPUT_KEYS, _OUTPUT_TYPES)
        )


NODE_CLASS_MAPPINGS = {INFO_ID: VideoInfoLogicLite}
NODE_DISPLAY_NAME_MAPPINGS = {INFO_ID: DISPLAY_NAME}
