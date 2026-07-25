"""无模型权重时的确定性离线演示。

它只根据示例图片中的彩色区域给出探针结果，用来验证文件输入、结果保存与讲解流程，不能替代真正的 YOLO 推理。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


CLASS_NAMES = ["person", "helmet", "no_helmet", "fire_extinguisher", "smoke", "fire"]


def detect(image_path: str | Path) -> list[dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    pixels = image.load()
    candidates = []
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            r, g, b = pixels[x, y]
            if r > 200 and g < 90 and b < 90:
                candidates.append((x, y, "fire"))
            elif r > 180 and 120 < g < 220 and b < 100:
                candidates.append((x, y, "fire_extinguisher"))
            elif r < 100 and g < 100 and b < 100:
                candidates.append((x, y, "person"))
    if not candidates:
        return [{"class_id": 0, "class_name": "person", "confidence": 0.51, "box": [0.25, 0.2, 0.5, 0.8]}]
    grouped: dict[str, list[tuple[int, int]]] = {}
    for x, y, name in candidates:
        grouped.setdefault(name, []).append((x, y))
    detections = []
    for name, points in grouped.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, x2 = max(0, min(xs) - 12), min(width - 1, max(xs) + 12)
        y1, y2 = max(0, min(ys) - 12), min(height - 1, max(ys) + 12)
        class_id = CLASS_NAMES.index(name)
        detections.append({
            "class_id": class_id,
            "class_name": name,
            "confidence": round(0.63 + 0.04 * (class_id % 3), 2),
            "box": [round(x1 / width, 4), round(y1 / height, 4), round(x2 / width, 4), round(y2 / height, 4)],
        })
    return detections


def draw_detections(image_path: str | Path, output_path: str | Path) -> list[dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    detections = detect(image_path)
    colors = {"fire": (220, 30, 30), "fire_extinguisher": (232, 145, 30), "person": (20, 80, 180)}
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        box = (x1 * width, y1 * height, x2 * width, y2 * height)
        color = colors.get(item["class_name"], (0, 120, 100))
        draw.rectangle(box, outline=color, width=4)
        label = f"{item['class_name']} {item['confidence']:.2f}"
        draw.rectangle((box[0], max(0, box[1] - 22), box[0] + 170, box[1]), fill=color)
        draw.text((box[0] + 4, max(0, box[1] - 20)), label, fill="white")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return detections

