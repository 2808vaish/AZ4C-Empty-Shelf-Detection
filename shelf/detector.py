
"""Part A: detect products and empty facings using classical computer vision."""

from __future__ import annotations

from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image, ImageFilter

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

# Approximate product dimensions from data/generate.py
PRODUCTS = {
    "Biscuits": (72, 46),
    "Cereal": (56, 84),
    "Juice": (34, 78),
    "Soap": (46, 32),
    "Noodles": (60, 58),
    "Tea": (46, 66),
}

# Approximate hue ranges in Pillow's HSV representation (0-255).
HUE_RANGES = {
    "Biscuits": [(8, 28)],
    "Cereal": [(25, 45)],
    "Juice": [(55, 110)],
    "Soap": [(130, 175)],
    "Noodles": [(0, 8), (245, 255)],
    "Tea": [(175, 220)],
}


def _components(mask):
    """Find connected components in a binary mask."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    ys, xs = np.where(mask)

    for sy, sx in zip(ys, xs):
        if visited[sy, sx]:
            continue

        queue = deque([(sy, sx)])
        visited[sy, sx] = True

        x_min = x_max = sx
        y_min = y_max = sy
        area = 0

        while queue:
            y, x = queue.popleft()
            area += 1

            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)

            for ny, nx in (
                (y - 1, x), (y + 1, x),
                (y, x - 1), (y, x + 1)
            ):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        if area >= 100:
            components.append(
                (x_min, y_min, x_max + 1, y_max + 1, area)
            )

    return components


def detect(image_path: str | Path) -> list[dict]:
    """Detect visible products and estimate empty facings."""

    image = Image.open(image_path).convert("RGB")

    if image.size != (640, 480):
        image = image.resize((640, 480))

    hsv = np.asarray(image.convert("HSV"))
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    detections = []

    # Step 1: detect visible products by their dominant body colour.
    for label, ranges in HUE_RANGES.items():
        mask = np.zeros((480, 640), dtype=bool)

        for low, high in ranges:
            mask |= (hue >= low) & (hue <= high)

        # Ignore grey background and very dark pixels.
        mask &= (saturation > 65) & (value > 35)

        # Remove small holes and isolated noise.
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_image = mask_image.filter(ImageFilter.MaxFilter(3))
        mask_image = mask_image.filter(ImageFilter.MinFilter(3))
        mask = np.asarray(mask_image) > 0

        expected_w, expected_h = PRODUCTS[label]

        for x1, y1, x2, y2, area in _components(mask):
            width = x2 - x1
            height = y2 - y1

            # Reject components that are too small or too large.
            if not (expected_w * 0.65 <= width <= expected_w * 1.35):
                continue

            # Cereal's red top strip is not included in its yellow body.
            if label == "Cereal":
                if not (expected_h * 0.55 <= height <= expected_h * 1.15):
                    continue
                y1 = max(0, y1 - 20)
            else:
                if not (expected_h * 0.55 <= height <= expected_h * 1.3):
                    continue

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "label": label,
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "score": 0.75
            })

    # Step 2: group products that stand on approximately the same shelf.
    detections.sort(key=lambda d: (
        d["box"][3],
        d["box"][0]
    ))

    rows = []

    for detection in detections:
        bottom = detection["box"][3]
        matching_row = None

        for row in rows:
            if abs(row["bottom"] - bottom) <= 10:
                matching_row = row
                break

        if matching_row is None:
            rows.append({"bottom": bottom, "items": [detection]})
        else:
            matching_row["items"].append(detection)
            matching_row["bottom"] = int(
                np.mean([item["box"][3] for item in matching_row["items"]])
            )

    # Step 3: estimate gaps between neighbouring products.
    for row in rows:
        items = sorted(row["items"], key=lambda d: d["box"][0])

        for left, right in zip(items, items[1:]):
            lx1, ly1, lx2, ly2 = left["box"]
            rx1, ry1, rx2, ry2 = right["box"]

            distance = rx1 - lx2

            # Normal spacing is small; a much larger distance may
            # indicate one or more missing product facings.
            if distance <= 0:
                continue

            left_label = left["label"]
            right_label = right["label"]

            if left_label == right_label:
                expected_w = PRODUCTS[left_label][0]
            else:
                expected_w = min(
                    PRODUCTS[left_label][0],
                    PRODUCTS[right_label][0]
                )

            normal_spacing = 25
            missing_width = distance - normal_spacing

            if missing_width < expected_w * 0.65:
                continue

            number_missing = max(
                1,
                round((missing_width + normal_spacing) /
                      (expected_w + normal_spacing))
            )

            gap_width = missing_width / number_missing

            for index in range(number_missing):
                gx1 = int(lx2 + index * gap_width)
                gx2 = int(lx2 + (index + 1) * gap_width)

                if gx2 <= gx1:
                    continue

                gy1 = max(0, min(ly1, ry1))
                gy2 = min(480, max(ly2, ry2))

                detections.append({
                    "label": "gap",
                    "box": [gx1, gy1, gx2, gy2],
                    "score": 0.55
                })

    return detections
