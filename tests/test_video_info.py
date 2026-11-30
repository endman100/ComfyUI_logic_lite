"""Unit tests for Video Info (logic lite)."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "nodes" / "video_info.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")

# Mirrors the dict Load Video (logic lite) forwards on its video_info output
# after a 24 fps 768x1344 source is loaded with a lower rate, cap, and resize.
LOAD_VIDEO_INFO = {
    "source_fps": 24.0,
    "source_frame_count": 120,
    "source_duration": 5.0,
    "source_width": 768,
    "source_height": 1344,
    "loaded_fps": 8.0,
    "loaded_frame_count": 16,
    "loaded_duration": 2.0,
    "loaded_width": 512,
    "loaded_height": 896,
}

FORBIDDEN_BRANDING = (
    "🎥",
    "🅥",
    "🅗",
    "🅢",
    "🟨",
    "🟦",
    "VideoHelperSuite",
    "Video Helper Suite",
    "Kosinkadink",
)


def load_module():
    name = "logic_lite_video_info_test"
    spec = importlib.util.spec_from_file_location(name, SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


def load_video_return_types():
    tree = ast.parse((ROOT / "nodes" / "load_video.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "LoadVideoLogicLite":
            for item in node.body:
                if isinstance(item, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "RETURN_TYPES"
                    for target in item.targets
                ):
                    return ast.literal_eval(item.value)
    raise AssertionError("LoadVideoLogicLite.RETURN_TYPES not found")


class VideoInfoLogicLiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()
        cls.node = cls.module.VideoInfoLogicLite

    def test_registers_neutral_class_and_display_names(self):
        module = self.module
        self.assertEqual(module.NODE_CLASS_MAPPINGS, {module.INFO_ID: self.node})
        self.assertEqual(module.NODE_DISPLAY_NAME_MAPPINGS, {module.INFO_ID: module.DISPLAY_NAME})
        self.assertEqual(module.INFO_ID, "VideoInfoLogicLite")
        self.assertEqual(module.DISPLAY_NAME, "Video Info (logic lite)")

    def test_input_socket_matches_load_video_logic_lite(self):
        node = self.node
        self.assertEqual(load_video_return_types()[3], "VHS_VIDEOINFO")
        self.assertEqual(node.INPUT_TYPES()["required"]["video_info"], ("VHS_VIDEOINFO",))
        self.assertEqual(node.CATEGORY, "video")
        self.assertEqual(node.FUNCTION, "get_video_info")
        self.assertEqual(
            node.RETURN_NAMES,
            (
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
            ),
        )
        self.assertEqual(
            node.RETURN_TYPES,
            ("FLOAT", "INT", "FLOAT", "INT", "INT", "FLOAT", "INT", "FLOAT", "INT", "INT"),
        )

    def test_unpacks_load_video_logic_lite_video_info(self):
        result = self.node().get_video_info(LOAD_VIDEO_INFO)
        expected = (24.0, 120, 5.0, 768, 1344, 8.0, 16, 2.0, 512, 896)
        self.assertEqual(result, expected)
        self.assertEqual(len(result), 10)
        for value, kind in zip(result, self.node.RETURN_TYPES):
            if kind == "INT":
                self.assertIsInstance(value, int)
                self.assertNotIsInstance(value, bool)
            else:
                self.assertIsInstance(value, float)

    def test_missing_keys_use_typed_defaults(self):
        result = self.node().get_video_info({"source_fps": 24})
        self.assertEqual(result[0], 24.0)
        self.assertIsInstance(result[0], float)
        self.assertEqual(result[1:], (0, 0.0, 0, 0, 0.0, 0, 0.0, 0, 0))
        for value, kind in zip(result, self.node.RETURN_TYPES):
            self.assertIsInstance(value, int if kind == "INT" else float)
            if kind == "INT":
                self.assertNotIsInstance(value, bool)

    def test_non_mapping_input_uses_defaults(self):
        self.assertEqual(self.node().get_video_info(None), (0.0, 0, 0.0, 0, 0, 0.0, 0, 0.0, 0, 0))

    def test_source_has_no_original_repo_branding(self):
        module = self.module
        comments = "\n".join(line for line in SOURCE.splitlines() if line.lstrip().startswith("#"))
        display_and_docs = "\n".join((
            module.DISPLAY_NAME,
            module.INFO_ID,
            self.node.DESCRIPTION or "",
            comments,
        ))
        for token in FORBIDDEN_BRANDING:
            self.assertNotIn(token, display_and_docs, token)
            self.assertNotIn(token, SOURCE, token)
        self.assertFalse(module.INFO_ID.startswith("VHS_"))
        self.assertNotIn("VHS_", module.DISPLAY_NAME)
        # The socket type string is required for wiring; it must not appear in comments
        # as product attribution, and display / class names stay de-identified.
        self.assertEqual(self.node.INPUT_TYPES()["required"]["video_info"][0], "VHS_VIDEOINFO")


if __name__ == "__main__":
    unittest.main()
