# results

- `demo_metrics.json`：演示基线指标，方便表格和 PPT 说明记录格式。
- `demo_predictions.json`：离线演示结果摘要。
- `predict_demo/`：运行 `python src/predict.py --demo ...` 后生成的带框图片和 `predictions.json`。

真实训练时，把 `evaluate.py` 的输出保存到新的实验目录，不要覆盖演示基线文件。

