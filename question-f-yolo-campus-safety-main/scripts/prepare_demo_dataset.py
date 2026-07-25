"""生成小型合成 YOLO 数据集，仅用于离线工程演示。"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


W, H = 640, 384
COLORS = {
    "person": (20, 20, 20),
    "helmet": (30, 110, 235),
    "no_helmet": (160, 90, 50),
    "fire_extinguisher": (230, 150, 30),
    "smoke": (160, 160, 160),
    "fire": (220, 40, 40),
}
CLASS_IDS = {name: index for index, name in enumerate(COLORS)}


def make_item(index: int, split: str, out_root: Path, rng: random.Random) -> None:
    image = Image.new("RGB", (W, H), (226, 232, 238))
    draw = ImageDraw.Draw(image)
    # 背景线条，模拟走廊/实验室的几何结构。
    draw.rectangle((30, 42, W - 30, H - 28), outline=(100, 116, 132), width=3)
    draw.line((40, 100, W - 40, 100), fill=(142, 154, 164), width=2)
    draw.line((110, 50, 110, H - 36), fill=(142, 154, 164), width=2)
    draw.line((460, 50, 460, H - 36), fill=(142, 154, 164), width=2)

    objects = []
    if index % 2 == 0:
        objects.append((0, "person", 150 + index * 4, 138, 90, 180))
        objects.append((1, "helmet", 168 + index * 4, 110, 55, 35))
    else:
        objects.append((2, "no_helmet", 150 + index * 4, 138, 90, 180))
    if index % 3 == 0:
        objects.append((3, "fire_extinguisher", 400, 180, 42, 92))
    if index % 4 == 0:
        objects.append((4, "smoke", 450, 72, 88, 62))
    if index % 5 == 0:
        objects.append((5, "fire", 480, 222, 68, 80))

    labels = []
    for class_id, name, x, y, w, h in objects:
        fill = COLORS[name]
        if name == "person":
            draw.ellipse((x + 22, y - 36, x + 68, y + 10), fill=fill)
            draw.rectangle((x + 10, y + 10, x + 80, y + 126), fill=fill)
            draw.line((x + 22, y + 126, x + 5, y + 176), fill=fill, width=14)
            draw.line((x + 68, y + 126, x + 86, y + 176), fill=fill, width=14)
        elif name in {"helmet", "no_helmet"}:
            draw.ellipse((x, y, x + w, y + h), fill=fill)
        else:
            draw.rectangle((x, y, x + w, y + h), fill=fill)
            if name == "fire":
                draw.polygon([(x + 18, y + h), (x + 30, y + 24), (x + 44, y + h)], fill=(255, 190, 40))
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        labels.append(f"{class_id} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")

    draw.text((48, 55), f"campus safety demo / {split} {index:02d}", fill=(44, 56, 68))
    image_path = out_root / "images" / split / f"scene_{index:02d}.png"
    label_path = out_root / "labels" / split / f"scene_{index:02d}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path)
    label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/demo")
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--val", type=int, default=4)
    args = parser.parse_args()
    out_root = Path(args.out)
    rng = random.Random(args.seed)
    for i in range(args.train):
        make_item(i, "train", out_root, rng)
    for i in range(args.val):
        make_item(i + args.train, "val", out_root, rng)
    yaml = """path: .\ntrain: images/train\nval: images/val\n\nnames:\n  0: person\n  1: helmet\n  2: no_helmet\n  3: fire_extinguisher\n  4: smoke\n  5: fire\n"""
    (out_root / "dataset.yaml").write_text(yaml, encoding="utf-8")
    print(f"已生成 {args.train} 张训练图、{args.val} 张验证图: {out_root.resolve()}")


if __name__ == "__main__":
    main()

