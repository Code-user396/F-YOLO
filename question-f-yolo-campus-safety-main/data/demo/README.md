# demo data

这里是由 `scripts/prepare_demo_dataset.py` 生成的小型合成 YOLO 数据集，共 8 张训练图、4 张验证图。画面只用于验证：

- 图片与同名标签是否能被正确读取；
- YOLO 坐标是否归一化；
- 推理结果是否能保存到 `results/predict_demo/`。

它不代表真实校园场景，也不能用于证明模型精度。正式实验请替换为完成脱敏、去重和人工复核的真实数据。

