"""YOLO 训练入口。

示例：
python src/train.py --data configs/campus_safety.yaml --model yolo11n.pt --epochs 50
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练校园安全目标检测模型")
    parser.add_argument("--data", default="configs/campus_safety.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="0、1 或 cpu")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="campus_safety_v1")
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"数据配置不存在: {data_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("未安装 ultralytics，请先运行：python -m pip install -r requirements.txt") from exc

    model = YOLO(args.model)
    result = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        patience=20,
        plots=True,
        verbose=True,
    )
    print(f"训练完成，输出目录: {result.save_dir}")


if __name__ == "__main__":
    main()

