
def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """Generate restocking instructions from detected gaps and the planogram."""

    result = []

    for image_name, layout in planogram.items():
        location = layout["location"]
        detections = detections_by_image.get(image_name, [])

        for shelf in sorted(layout["shelves"], key=lambda s: s["shelf"]):
            for section in shelf["sections"]:
                gap_count = 0

                for detection in detections:
                    if detection["label"] != "gap":
                        continue

                    if detection["score"] < 0.5:
                        continue

                    box = detection["box"]
                    center_x = (box[0] + box[2]) / 2
                    center_y = (box[1] + box[3]) / 2

                    if not (shelf["y1"] <= center_y < shelf["y2"]):
                        continue

                    if section["x1"] <= center_x < section["x2"]:
                        gap_count += 1

                if gap_count > 0:
                    gap_word = "gap" if gap_count == 1 else "gaps"
                    result.append(
                        f"{location}, shelf {shelf['shelf']}: "
                        f"{gap_count} {gap_word}, restock {section['product']}"
                    )

    return result
