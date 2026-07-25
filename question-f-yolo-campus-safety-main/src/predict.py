"""图片/视频推理入口，支持真实 YOLO 与离线 mock 演示。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校园安全目标识别推理")
    parser.add_argument("--source", default="data/demo/images/val")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--project", default="results/predict")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--demo", action="store_true", help="使用无权重的离线演示探针")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    output_dir = Path(args.project)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = [source] if source.is_file() else sorted(source.glob("*.png")) + sorted(source.glob("*.jpg"))
    if not image_files:
        raise SystemExit(f"没有找到图片: {source}")

    if args.demo or not args.weights:
        from mock_detector import draw_detections
        rows = []
        for image_path in image_files:
            output_path = output_dir / image_path.name
            detections = draw_detections(image_path, output_path)
            rows.append({"source": str(image_path), "output": str(output_path), "detections": detections})
        (output_dir / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"离线演示完成: {output_dir}")
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("未安装 ultralytics，请先运行：python -m pip install -r requirements.txt") from exc

    model = YOLO(args.weights)
    results = model.predict(
        source=str(source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=str(output_dir),
        name="predict",
        save=True,
        save_txt=True,
        save_conf=True,
        verbose=True,
    )
    print(f"推理完成，共处理 {len(results)} 个输入，输出目录: {output_dir}")


if __name__ == "__main__":
    main()

