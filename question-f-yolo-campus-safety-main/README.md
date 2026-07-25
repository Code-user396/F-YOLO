# 问题 F：基于 YOLO 的校园安全目标识别模型训练与演示

本项目面向“校园安全目标识别”场景，给出一套从数据组织、训练、验证到演示的完整工程骨架。目标是让组员拿到压缩包后，可以先用内置的小型合成数据完成离线演示，再替换为真实校园监控图片进行正式训练。

## 1. 项目目标

检测以下六类安全相关目标：

| 类别 ID | 类别名 | 场景含义 |
|---:|---|---|
| 0 | person | 人员 |
| 1 | helmet | 正确佩戴安全帽 |
| 2 | no_helmet | 未佩戴安全帽 |
| 3 | fire_extinguisher | 灭火器 |
| 4 | smoke | 烟雾 |
| 5 | fire | 明火 |

典型应用包括实验室、机房、施工维修区、宿舍楼公共区域和校园道路的安全巡检。真实部署时应根据学校场景重新定义类别、采集数据并进行隐私脱敏。

## 2. 文件结构

```text
question-f-yolo-campus-safety-main/
├─ .gitignore
├─ README.md
├─ requirements.txt
├─ 问题F_训练实验记录.xlsx         # 参数、指标与任务跟踪表
├─ configs/
│  └─ campus_safety.yaml             # 类别与数据集配置
├─ data/
│  └─ demo/                          # 可离线运行的合成示例数据
├─ figures/                          # 实验曲线、混淆矩阵、流程图
├─ ppt/
│  └─ 问题F_校园安全YOLO识别汇报.pptx
├─ src/
│  ├─ train.py                       # YOLO 训练入口
│  ├─ evaluate.py                    # 验证与指标导出
│  ├─ predict.py                     # 图片/视频推理入口
│  └─ mock_detector.py               # 无权重时的离线演示探针
├─ scripts/
│  ├─ prepare_demo_dataset.py        # 生成合成数据
│  └─ validate_dataset.py            # 检查 YOLO 标注
├─ docs/
│  ├─ 项目说明.md
│  ├─ 数据标注规范.md
│  ├─ 开发流程.md
│  └─ 演示讲解稿.md
├─ results/
│  ├─ demo_metrics.json              # 演示基线指标，非真实训练成绩
│  └─ demo_predictions.json          # 演示检测结果
```

## 3. 快速开始

### 3.1 安装环境

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3.2 检查示例数据

压缩包已经包含示例数据；如果需要重新生成，可执行：

```bash
python scripts/prepare_demo_dataset.py --out data/demo --seed 20260724
python scripts/validate_dataset.py --data data/demo/dataset.yaml
```

### 3.3 离线运行演示

没有下载权重时，可先运行确定性 mock detector，检查文件流和结果保存流程：

```bash
python src/predict.py --demo --source data/demo/images/val --project results/predict_demo
```

该模式只验证工程流程，不代表 YOLO 模型精度。

### 3.4 正式训练

准备真实数据后，修改 `configs/campus_safety.yaml` 的路径，并执行：

```bash
python src/train.py \
  --data configs/campus_safety.yaml \
  --model yolo11n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16 \
  --project runs/train \
  --name campus_safety_v1
```

训练完成后，最优权重通常位于 `runs/train/campus_safety_v1/weights/best.pt`。

### 3.5 验证与推理

```bash
python src/evaluate.py \
  --weights runs/train/campus_safety_v1/weights/best.pt \
  --data configs/campus_safety.yaml \
  --project results/eval

python src/predict.py \
  --weights runs/train/campus_safety_v1/weights/best.pt \
  --source path/to/image_or_video \
  --project results/predict
```

## 4. 数据要求

采用 YOLO 检测格式：每张图片对应一个同名 `.txt` 文件，每一行是：

```text
class_id center_x center_y width height
```

坐标均归一化到 0～1。建议真实数据按“场景、时间、摄像头”划分训练集和验证集，避免同一连续视频的相邻帧同时出现在两边。采集含人脸画面时，应遵循学校数据管理要求，默认进行脱敏并限制访问范围。

## 5. 评价指标

- `Precision`：预测为该类的目标中，真正例占比。
- `Recall`：真实目标中，被模型找出的占比。
- `mAP@0.5`：IoU=0.5 下的平均精度。
- `mAP@0.5:0.95`：IoU 0.5～0.95 的综合平均精度，更适合比较定位质量。
- `Inference ms/img`：单张图片端到端推理耗时，需注明设备。

`results/demo_metrics.json` 与 PPT 中的数值是为了展示表格与流程而设置的“演示基线”，不是学校真实数据上的实验结论。正式汇报时请使用 `evaluate.py` 导出的结果替换。

## 6. 交付建议

正式提交前，建议补齐：真实数据集统计、类别分布图、训练曲线、混淆矩阵、典型误检/漏检案例、设备信息、随机种子和最终权重哈希。演示时推荐采用“图片推理 → 视频推理 → 误检解释 → 后续改进”的顺序。
