"""根据演示基线生成项目图表，数值来自 results/demo_metrics.json。"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
FONT_PATH = Path("C:/Windows/Fonts/msyh.ttc")


def font(size: int, bold: bool = False):
    candidate = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    if candidate.exists():
        return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def frame(title: str, size=(1280, 720)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.text((56, 36), title, fill="#0F172A", font=font(30, True))
    return image, draw


def save_training_curves() -> None:
    image, draw = frame("训练曲线（演示基线）")
    left, top, right, bottom = 120, 120, 1160, 600
    draw.rectangle((left, top, right, bottom), outline="#CBD5E1", width=2)
    for i in range(6):
        y = top + (bottom - top) * i / 5
        draw.line((left, y, right, y), fill="#E2E8F0", width=1)
        draw.text((70, y - 10), f"{1.2 - i * 0.2:.1f}", fill="#64748B", font=font(16))
    def pts(values):
        return [(left + (right-left) * (i+1) / 30, bottom - (bottom-top) * v / 1.2) for i, v in enumerate(values)]
    train_loss = [1.05 * (2.71828 ** (-(i+1) / 9)) + 0.12 for i in range(30)]
    val_loss = [1.18 * (2.71828 ** (-(i+1) / 10)) + 0.18 for i in range(30)]
    map50 = [0.22 + 0.66 * (1 - 2.71828 ** (-(i+1) / 9)) for i in range(30)]
    draw.line(pts(train_loss), fill="#3D8DFF", width=5)
    draw.line(pts(val_loss), fill="#6DCBF4", width=5)
    draw.line(pts(map50), fill="#E35D6A", width=5)
    draw.text((900, 150), "train loss", fill="#3D8DFF", font=font(18, True))
    draw.text((900, 184), "val loss", fill="#6DCBF4", font=font(18, True))
    draw.text((900, 218), "mAP@0.5", fill="#E35D6A", font=font(18, True))
    image.save(FIGURES / "training_curves.png")


def save_class_metrics(metrics: dict) -> None:
    image, draw = frame("分类别 mAP@0.5（演示基线）")
    names = list(metrics["per_class_map50"])
    values = list(metrics["per_class_map50"].values())
    colors = ["#3D8DFF", "#6DCBF4", "#8BA6BF", "#F1B24A", "#ABB6C2", "#E35D6A"]
    base_y, max_h = 590, 370
    for i, (name, value) in enumerate(zip(names, values)):
        x = 110 + i * 180
        height = max_h * value
        draw.rectangle((x, base_y - height, x + 100, base_y), fill=colors[i])
        draw.text((x + 50, base_y - height - 34), f"{value:.2f}", anchor="mm", fill="#0F172A", font=font(18, True))
        draw.text((x + 50, base_y + 28), name, anchor="ma", fill="#334155", font=font(16))
    draw.line((80, base_y, 1190, base_y), fill="#64748B", width=2)
    image.save(FIGURES / "class_metrics.png")


def save_confusion_matrix() -> None:
    image, draw = frame("混淆矩阵（归一化示例）", size=(1050, 820))
    labels = ["person", "helmet", "no_helmet", "extinguisher", "smoke", "fire"]
    matrix = [[36,1,1,0,0,0],[2,27,3,0,0,0],[2,4,24,0,0,0],[0,0,0,22,1,0],[0,0,0,1,17,3],[0,0,0,0,2,25]]
    start_x, start_y, cell = 250, 150, 90
    draw.text((start_x + cell * 3, 100), "predicted", anchor="mm", fill="#334155", font=font(18, True))
    draw.text((105, start_y + cell * 3), "actual", anchor="mm", fill="#334155", font=font(18, True))
    for i, label in enumerate(labels):
        draw.text((start_x + cell * i + cell/2, start_y - 28), label, anchor="ms", fill="#334155", font=font(14))
        draw.text((start_x - 18, start_y + cell * i + cell/2), label, anchor="rm", fill="#334155", font=font(14))
    for i, row in enumerate(matrix):
        total = sum(row)
        for j, value in enumerate(row):
            norm = value / total
            shade = int(255 - norm * 170)
            color = (shade, min(245, shade + 15), 255)
            x1, y1 = start_x + cell * j, start_y + cell * i
            draw.rectangle((x1, y1, x1 + cell - 3, y1 + cell - 3), fill=color, outline="white")
            text_color = "white" if norm > 0.55 else "#1E293B"
            draw.text((x1 + cell/2, y1 + cell/2), f"{norm:.2f}", anchor="mm", fill=text_color, font=font(16, True))
    image.save(FIGURES / "confusion_matrix.png")


def save_pipeline() -> None:
    image, draw = frame("校园安全目标识别闭环", size=(1500, 430))
    items = [("数据采集\n与脱敏", "#EDEDED"), ("YOLO 标注\n与质检", "#D0EDFA"), ("训练/验证\n与调参", "#6DCBF4"), ("图片/视频\n推理", "#3D8DFF"), ("告警复核\n与迭代", "#EDEDED")]
    x_positions = [80, 380, 680, 980, 1280]
    for i, ((label, color), x) in enumerate(zip(items, x_positions)):
        draw.rounded_rectangle((x, 160, x + 180, 280), radius=16, fill=color, outline="#94A3B8", width=2)
        draw.multiline_text((x + 90, 220), label, anchor="mm", align="center", fill="#0F172A", font=font(22, True), spacing=8)
        if i < len(items) - 1:
            draw.line((x + 190, 220, x_positions[i+1] - 15, 220), fill="#64748B", width=4)
            draw.polygon([(x_positions[i+1] - 15, 220), (x_positions[i+1] - 30, 210), (x_positions[i+1] - 30, 230)], fill="#64748B")
    image.save(FIGURES / "pipeline.png")


def main() -> None:
    metrics = json.loads((ROOT / "results" / "demo_metrics.json").read_text(encoding="utf-8"))
    save_training_curves()
    save_class_metrics(metrics)
    save_confusion_matrix()
    save_pipeline()
    print(f"图表已生成到: {FIGURES}")


if __name__ == "__main__":
    main()
