"""Connected-background crop helpers for ComfyUI image and mask tensors."""

import logging
from math import ceil, isfinite

import torch
import torch.nn.functional as F


logger = logging.getLogger(__name__)


def _rgb_image(image):
    if image.ndim != 4 or min(image.shape[:3]) < 1 or image.shape[-1] < 3:
        raise ValueError("Expected a nonempty IMAGE [B,H,W,C] with at least three channels")
    return image[..., :3].float().clamp(0, 1).mul(255).round().to(torch.int32)


def _binary_mask(mask):
    if mask.ndim != 3 or min(mask.shape) < 1:
        raise ValueError("Expected a nonempty MASK [B,H,W]")
    return mask > 0.5


def _border_pixels(image):
    # Count every corner once, including for one-pixel-wide or -high inputs.
    if image.shape[0] == 1:
        return image[0]
    if image.shape[1] == 1:
        return image[:, 0]
    return torch.cat((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))


def _border_colour(rgb):
    edge = _border_pixels(rgb)
    bins = edge // 16
    keys = (bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]).long()
    winner = torch.bincount(keys, minlength=4096).argmax()
    samples = edge[keys == winner].sort(dim=0).values
    count = samples.shape[0]
    return ((samples[(count - 1) // 2] + samples[count // 2]).float() / 2).round().int()


def _rgb_distance(rgb, colour):
    return ((rgb - colour) ** 2).sum(dim=-1, dtype=torch.int32)


def _horizontal_or_vertical(mask, axis):
    if axis == 0:
        mask = mask.transpose(0, 1)
    grown = mask.clone()
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return grown if axis == 1 else grown.transpose(0, 1)


def _grow_one(mask, connectivity):
    if connectivity == "8":
        return F.max_pool2d(mask[None, None].float(), 3, stride=1, padding=1)[0, 0].bool()
    return _horizontal_or_vertical(mask, 0) | _horizontal_or_vertical(mask, 1)


def _expand(mask, radius):
    """Binary square dilation, using separable sliding sums for wider kernels."""
    if radius == 0:
        return mask
    if radius == 1:
        return _horizontal_or_vertical(_horizontal_or_vertical(mask, 1), 0)
    for axis in (0, 1):
        if axis == 0:
            mask = mask.transpose(0, 1)
        width = mask.shape[1]
        before = F.pad(mask, (radius + 1, radius)).cumsum(dim=1, dtype=torch.int32)
        mask = before[:, 2 * radius + 1:2 * radius + 1 + width] > before[:, :width]
        if axis == 0:
            mask = mask.transpose(0, 1)
    return mask


def _max_neighbours(labels, connectivity):
    values = labels[None, None].double()
    if connectivity == "8":
        result = F.max_pool2d(values, 3, stride=1, padding=1)
    else:
        horizontal = F.max_pool2d(values, (1, 3), stride=1, padding=(0, 1))
        vertical = F.max_pool2d(values, (3, 1), stride=1, padding=(1, 0))
        result = torch.maximum(horizontal, vertical)
    return result[0, 0].long()


def _label_components(mask, connectivity="8"):
    """Propagate max labels to neighbours with pointer jumping between rounds.

    Labels and parents only ever increase, and a parent link can only join
    neighbours in the same foreground component. At convergence, each
    component has the label of its largest raster index, and background is 0.
    """
    index = torch.arange(mask.numel() + 1, device=mask.device)
    labels = index[1:].view_as(mask).masked_fill(~mask, 0)
    rounds = 0
    while True:
        neighbours = _max_neighbours(labels, connectivity).masked_fill(~mask, 0)
        rounds += 1
        if torch.equal(labels, neighbours):
            return labels, rounds
        parents = index.clone()
        # Existing non-root indices are never looked up as parents in this step.
        parents.scatter_reduce_(0, labels.flatten(), neighbours.flatten(), reduce="amax")
        # The destination labels only need the ancestry of active roots.
        roots = parents[labels]
        while True:
            jumped = parents[roots]
            if torch.equal(roots, jumped):
                break
            parents = parents[parents]
            roots = jumped
        labels = roots


def _flood_fill(candidate, connectivity="4"):
    reached = torch.zeros_like(candidate)
    reached[0] = candidate[0]
    reached[-1] = candidate[-1]
    reached[:, 0] = candidate[:, 0]
    reached[:, -1] = candidate[:, -1]
    if not reached.any():
        return reached, 0
    # Check in batches to avoid a device synchronization on every wave.
    cap = sum(candidate.shape)
    for start in range(0, cap, 8):
        before = reached
        for _ in range(min(8, cap - start)):
            reached = _grow_one(reached, connectivity) & candidate
        if torch.equal(before, reached):
            return reached, min(start + 8, cap)
    if torch.equal(_grow_one(reached, connectivity) & candidate, reached):
        return reached, cap
    # Winding passages can have path lengths greater than H+W.
    logger.warning("Border Flood Fill exceeded %d iterations; using exact connected labels", cap)
    labels, _ = _label_components(candidate, connectivity)
    touches = torch.zeros(candidate.numel() + 1, dtype=torch.bool, device=candidate.device)
    touches[_border_pixels(labels)] = True
    touches[0] = False
    return touches[labels], cap


def _foreground(distance, threshold, connectivity):
    # RGB squared distances are integers; use an integer cutoff for a strict test.
    candidate = distance == 0 if threshold == 0 else distance < ceil(min(threshold, 442) ** 2)
    background, rounds = _flood_fill(candidate, connectivity)
    return ~background, background, rounds


def _morphology(mask, close, opening):
    # Erosion is dilation of the inverse with the same in-image neighbourhood.
    if close:
        mask = ~_expand(~_expand(mask, close), close)
    if opening:
        mask = _expand(~_expand(~mask, opening), opening)
    return mask


def _component_counts(labels):
    counts = torch.bincount(labels.flatten(), minlength=labels.numel() + 1)
    counts[0] = 0
    return counts


def _largest_component(labels, counts):
    # The reference orders area ties by the last first-seen raster position.
    tied = counts == counts.max()
    first = torch.full_like(counts, labels.numel())
    order = torch.arange(labels.numel(), device=labels.device)
    first.scatter_reduce_(0, labels.flatten(), order, reduce="amin")
    return first.masked_fill(~tied, -1).argmax()


def _attach(labels, anchors, gap):
    keep = anchors[labels]
    while True:
        nearby = anchors.clone()
        nearby[labels[_expand(keep, gap)]] = True
        nearby[0] = False
        if torch.equal(anchors, nearby):
            return keep
        anchors = nearby
        keep = anchors[labels]


def _bounds(mask):
    ys = torch.where(mask.any(dim=1))[0]
    xs = torch.where(mask.any(dim=0))[0]
    if xs.numel() == 0:
        return None
    return torch.stack((xs[0], ys[0], xs[-1] + 1, ys[-1] + 1)).tolist()


def _floor_drops(rgb, main, main_area, threshold, ratio, close, opening, edge_margin, connectivity):
    _, top, _, bottom = _bounds(main)
    start = bottom - max(1, round(0.18 * (bottom - top)))
    band = rgb[start:]
    distance = _rgb_distance(band, _border_colour(rgb))
    maximum = band.amax(dim=2)
    distance.masked_fill_((maximum - band.amin(dim=2) < 18) & (maximum >= 175), 0)
    foreground, _, _ = _foreground(distance, threshold, connectivity)
    labels, _ = _label_components(_morphology(foreground, close, opening))
    counts = _component_counts(labels)
    anchors = counts >= max(1, ceil(ratio * main_area))
    anchors[labels[:3].flatten()] = True
    anchors[0] = False
    if not anchors.any():
        return start, torch.zeros_like(foreground)
    keep = _attach(labels, anchors, 5)
    return start, _expand((labels != 0) & ~keep, edge_margin) & ~_expand(keep, 3)


def _check_threshold(threshold, connectivity):
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("X must be finite and nonnegative")
    if connectivity not in ("4", "8"):
        raise ValueError("Connectivity must be 4 or 8")


class BorderFloodFill:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "X": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 442.0, "step": 0.1}),
            "connectivity": (["4", "8"],),
        }}

    RETURN_TYPES = ("MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("foreground", "background", "background_colour")
    FUNCTION = "fill"
    CATEGORY = "mask"

    def fill(self, image, X=10.0, connectivity="4"):
        _check_threshold(X, connectivity)
        foregrounds, backgrounds, colours = [], [], []
        for rgb in _rgb_image(image):
            colour = _border_colour(rgb)
            foreground, background, _ = _foreground(_rgb_distance(rgb, colour), X, connectivity)
            foregrounds.append(foreground)
            backgrounds.append(background)
            colours.append(colour)
        return (torch.stack(foregrounds).float(), torch.stack(backgrounds).float(),
                torch.stack(colours).float().reshape(-1, 1, 1, 3) / 255)


class MaskComponentFilter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "min_area_ratio": ("FLOAT", {"default": 0.08, "min": 0.001, "max": 1.0, "step": 0.001}),
                "max_distance": ("INT", {"default": 24, "min": 0, "max": 1024}),
                "close_radius": ("INT", {"default": 1, "min": 0, "max": 128}),
                "open_radius": ("INT", {"default": 1, "min": 0, "max": 128}),
                "edge_margin": ("INT", {"default": 4, "min": 0, "max": 128}),
                "floor_shadow": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image": ("IMAGE",),
                "X": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 442.0, "step": 0.1}),
                "background_connectivity": (["4", "8"],),
            },
        }

    RETURN_TYPES = ("MASK", "MASK")
    RETURN_NAMES = ("kept", "removed")
    FUNCTION = "filter"
    CATEGORY = "mask"

    def filter(self, mask, min_area_ratio=0.08, max_distance=24, close_radius=1, open_radius=1,
               edge_margin=4, floor_shadow=False, image=None, X=10.0, background_connectivity="4"):
        foregrounds = _binary_mask(mask)
        if not 0 < min_area_ratio <= 1 or min(max_distance, close_radius, open_radius, edge_margin) < 0:
            raise ValueError("Area ratio must be in (0, 1] and pixel radii must be nonnegative")
        if floor_shadow:
            _check_threshold(X, background_connectivity)
            if image is None or image.shape[:3] != foregrounds.shape or image.device != mask.device:
                raise ValueError("Floor shadow analysis requires an IMAGE matching the MASK batch, size and device")
            rgb = _rgb_image(image)
        keeps, removals = [], []
        for i, foreground in enumerate(foregrounds):
            labels, _ = _label_components(_morphology(foreground, close_radius, open_radius))
            counts = _component_counts(labels)
            area = int(counts.max())
            if area == 0:
                keeps.append(foreground & False)
                removals.append(foreground & False)
                continue
            if min_area_ratio == 1 or floor_shadow:
                largest = _largest_component(labels, counts)
            if min_area_ratio == 1:
                anchors = torch.zeros_like(counts, dtype=torch.bool)
                anchors[largest] = True
            else:
                anchors = counts >= ceil(min_area_ratio * area)
            keep = _attach(labels, anchors, max_distance)
            paint = _expand((labels != 0) & ~keep, edge_margin) & ~_expand(keep, 2)
            if floor_shadow:
                start, drops = _floor_drops(rgb[i], labels == largest, area, X, min_area_ratio,
                                            close_radius, open_radius, edge_margin, background_connectivity)
                paint[start:] |= drops
            keeps.append(keep & ~paint)
            removals.append(paint)
        return torch.stack(keeps).float(), torch.stack(removals).float()


class MaskBBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "padding": ("INT", {"default": 12, "min": 0, "max": 4096}),
        }}

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("x1", "y1", "x2", "y2", "width", "height")
    FUNCTION = "bbox"
    CATEGORY = "mask"

    def bbox(self, mask, padding=12):
        masks = _binary_mask(mask)
        if padding < 0:
            raise ValueError("Padding must be nonnegative")
        if masks.shape[0] > 1:
            logger.warning("Mask BBox returns only the first image's crop; use batch size 1 with ImageCrop")
        height, width = masks.shape[-2:]
        boxes = []
        for item in masks:
            box = _bounds(item)
            if box is None:
                logger.warning("Mask BBox received an empty mask; using the full image")
                boxes.append((0, 0, width, height))
            else:
                x1, y1, x2, y2 = box
                boxes.append((max(0, x1 - padding), max(0, y1 - padding),
                              min(width, x2 + padding), min(height, y2 + padding)))
        x1, y1, x2, y2 = boxes[0]
        return x1, y1, x2, y2, x2 - x1, y2 - y1


NODE_CLASS_MAPPINGS = {
    "Border Flood Fill (logic lite)": BorderFloodFill,
    "Mask Component Filter (logic lite)": MaskComponentFilter,
    "Mask BBox (logic lite)": MaskBBox,
}
NODE_DISPLAY_NAME_MAPPINGS = {name: name for name in NODE_CLASS_MAPPINGS}
