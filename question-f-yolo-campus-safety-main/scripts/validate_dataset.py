"""检查 YOLO 数据集路径、图片和归一化标注。"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

try:
    import yaml
except ImportError:  # 让最小离线演示不依赖额外解析库
    yaml = None


def load_config(path: Path) -> dict:
    if yaml is not None:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    config = {"path": ".", "train": "images/train", "val": "images/val", "names": {}}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "names:":
            section = "names"
            continue
        if section == "names" and line[:1].isdigit() and ":" in line:
            key, value = line.split(":", 1)
            config["names"][int(key.strip())] = value.strip()
            continue
        section = None
        if ":" in line:
            key, value = line.split(":", 1)
            config[key.strip()] = value.strip()
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demo/dataset.yaml")
    args = parser.parse_args()
    config_path = Path(args.data).resolve()
    config = load_config(config_path)
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()
    names = config.get("names", {})
    errors = []
    image_count = 0
    label_count = 0
    for split in ("train", "val"):
        image_dir = root / config[split]
        label_dir = root / "labels" / split
        for image_path in sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg")):
            image_count += 1
            try:
                Image.open(image_path).verify()
            except Exception as exc:
                errors.append(f"图片损坏: {image_path} ({exc})")
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                errors.append(f"缺少标注: {label_path}")
                continue
            label_count += 1
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"标注列数错误: {label_path}:{line_no}")
                    continue
                class_id, *coords = parts
                if int(float(class_id)) not in {int(k) for k in names}:
                    errors.append(f"类别 ID 不在 names 中: {label_path}:{line_no}")
                if any(not 0 <= float(v) <= 1 for v in coords):
                    errors.append(f"坐标未归一化: {label_path}:{line_no}")
    print(f"图片数: {image_count}; 有标注图片数: {label_count}")
    if errors:
        for error in errors:
            print("ERROR", error)
        raise SystemExit(1)
    print("数据集检查通过")


if __name__ == "__main__":
    main()
