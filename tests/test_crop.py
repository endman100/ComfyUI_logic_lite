"""CPU regressions for the crop nodes without a running ComfyUI."""

import importlib.util
from pathlib import Path
import unittest

import torch


def load_node(name):
    path = Path(__file__).resolve().parents[1] / "nodes" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"logic_lite_{name}_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


crop = load_node("crop")


class CropTests(unittest.TestCase):
    def test_border_vote_rounds_even_sample_median(self):
        image = torch.ones((1, 2, 2, 3))
        image[0, 0, :, 0] = torch.tensor([248, 249]) / 255
        image[0, 1, :, 0] = torch.tensor([252, 253]) / 255
        _, _, colour = crop.BorderFloodFill().fill(image)
        self.assertEqual(colour.mul(255).round().view(-1).tolist(), [250, 255, 255])

    def test_diagonal_background_connectivity(self):
        image = torch.zeros((1, 5, 5, 3))
        image[0, 0, :] = 1
        image[0, -1, :] = 1
        image[0, :, 0] = 1
        image[0, :, -1] = 1
        image[0, 2, 2] = 1
        image[0, 1, 1] = 1
        node = crop.BorderFloodFill()
        foreground, background, _ = node.fill(image, X=0, connectivity="4")
        self.assertTrue(foreground[0, 2, 2])
        self.assertTrue(torch.equal(foreground + background, torch.ones_like(background)))
        self.assertTrue(node.fill(image, X=0, connectivity="8")[1][0, 2, 2])

    def test_winding_background_uses_exact_fallback(self):
        candidate = torch.zeros((27, 27), dtype=torch.bool)
        candidate[1:26:2, 1:26] = True
        candidate[2:25:4, 25] = True
        candidate[4:25:4, 1] = True
        candidate[0, 1] = True
        with self.assertLogs(crop.logger, "WARNING"):
            filled, rounds = crop._flood_fill(candidate)
        self.assertEqual(rounds, 54)
        self.assertTrue(torch.equal(filled, candidate))

    def test_relative_area_attachment_and_fringe(self):
        mask = torch.zeros((1, 26, 36))
        mask[0, 6:14, 2:10] = 1
        mask[0, 7:9, 13:15] = 1
        mask[0, 7:9, 18:20] = 1
        mask[0, 6:8, 27:29] = 1
        keep, remove = crop.MaskComponentFilter().filter(
            mask, min_area_ratio=.2, max_distance=4, close_radius=0, open_radius=0, edge_margin=1
        )
        self.assertEqual(keep.sum().item(), 72)
        self.assertEqual(remove.sum().item(), 16)
        self.assertTrue(remove[0, 5, 26])
        self.assertEqual(crop.MaskBBox().bbox(keep, padding=2), (0, 4, 22, 16, 22, 12))

    def test_batch_and_empty_bbox(self):
        nonempty = torch.zeros((2, 7, 9))
        nonempty[0, 0:3, 5:9] = 1
        nonempty[1, 4:6, :2] = 1
        with self.assertLogs(crop.logger, "WARNING"):
            self.assertEqual(crop.MaskBBox().bbox(nonempty, padding=1), (4, 0, 9, 4, 5, 4))
        with self.assertLogs(crop.logger, "WARNING"):
            self.assertEqual(crop.MaskBBox().bbox(torch.zeros((1, 7, 9))), (0, 0, 9, 7, 9, 7))


class SelectionAndPaintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from unittest.mock import patch
        from types import ModuleType

        with patch.dict("sys.modules", {"cv2": ModuleType("cv2")}):
            cls.mask = load_node("mask")

    def test_min_max_and_index_keep_input_tensor_methods_intact(self):
        stack = torch.tensor([[[1, 0], [0, 0]], [[1, 1], [1, 0]], [[1, 1], [0, 0]]])
        small, large, middle = list(stack)
        seq = [small, large, middle]
        self.assertTrue(torch.equal(self.mask.MaskSelectionMaxSize().selection(stack)[0], stack[1:2]))
        self.assertTrue(torch.equal(self.mask.MaskSelectionMinSize().selection(stack)[0], stack[0:1]))
        self.assertIs(self.mask.MaskSelectionMaxSize().selection(seq)[0][0], large)
        self.assertIs(self.mask.MaskSelectionMinSize().selection(seq)[0][0], small)
        self.assertIs(self.mask.MaskSelectionByIndex().selection(seq, index=2)[0][0], middle)
        self.assertTrue(torch.equal(self.mask.MaskSelectionByIndex().selection(stack, index=2)[0], stack[2:3]))
        self.assertTrue(all(item.size() == (2, 2) for item in seq))

    def test_blend_broadcasts_single_pixel_background_exactly(self):
        image = torch.zeros((1, 101, 79, 3))
        paint = torch.ones((1, 101, 79))
        colour = torch.tensor([253, 254, 255]).reshape(1, 1, 1, 3).float() / 255
        actual = self.mask.ImageMaskBlendBackground().method(image, paint, colour)[0]
        self.assertTrue(torch.equal(actual, colour.expand_as(image)))
        self.assertEqual(actual.mul(255).to(torch.uint8)[0, 50, 35].tolist(), [253, 254, 255])
