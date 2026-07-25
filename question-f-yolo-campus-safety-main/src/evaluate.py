"""模型验证与指标导出入口。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证校园安全目标检测模型")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="configs/campus_safety.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="results/eval")
    return parser.parse_args()


def to_plain(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    return value


def main() -> None:
    args = parse_args()
    output_dir = Path(args.project)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("未安装 ultralytics，请先运行：python -m pip install -r requirements.txt") from exc

    model = YOLO(args.weights)
    metrics = model.val(
        data=str(Path(args.data).resolve()),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(output_dir),
        name="val",
        plots=True,
    )
    summary = {
        "source": "ultralytics.Model.val",
        "weights": str(Path(args.weights).resolve()),
        "data": str(Path(args.data).resolve()),
        "metrics": to_plain(getattr(metrics, "results_dict", {})),
    }
    out_path = output_dir / "metrics.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验证完成，指标已写入: {out_path}")


if __name__ == "__main__":
    main()

