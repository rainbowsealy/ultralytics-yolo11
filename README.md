# 🚀 YOLO11 目标检测项目

基于 [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) 的目标检测训练与评估项目。本项目使用 YOLO11 模型进行自定义数据集的目标检测任务，包含模型训练、预测、性能评估等完整流程。

---

## 📁 项目结构

```
├── ultralytics/            # Ultralytics YOLO 核心库
├── datasets/               # 自定义数据集
├── runs/                   # 训练运行结果（权重、日志、图表）
├── performance_results/    # 性能评估结果
├── docs/                   # 文档
├── examples/               # 示例代码
├── tests/                  # 测试文件
│
├── MyTrain.py              # 🔧 自定义训练脚本
├── MyPredict.py            # 🔍 模型预测与评估脚本
├── test.py                 # 🧪 测试脚本
├── transform.py            # 🔄 数据/模型转换脚本
├── picturejingque.py       # 📊 精确率分析脚本
├── 训练备份.py              # 💾 训练备份脚本
│
├── yolo11n.pt              # YOLO11n 预训练权重（检测）
├── yolo11n-seg.pt          # YOLO11n 预训练权重（分割）
├── yolo11n-pose.pt         # YOLO11n 预训练权重（姿态估计）
├── yolo11n-obb.pt          # YOLO11n 预训练权重（旋转框检测）
├── yolo11n-cls.pt          # YOLO11n 预训练权重（分类）
│
├── PR_Curve_Electric.png   # PR 曲线图
├── class_performance_analysis.png  # 类别性能分析图
│
├── pyproject.toml          # 项目配置与依赖声明
├── requirements.txt        # Python 环境依赖列表
└── README.md               # 本文件
```

---

## ✨ 功能特性

- **目标检测**：基于 YOLO11 的高精度目标检测
- **模型训练**：支持自定义数据集训练，提供 `MyTrain.py` 一键训练
- **模型评估**：`MyPredict.py` 提供详细的模型性能评估，包括 mAP、精确率、召回率等指标
- **多任务支持**：检测、实例分割、姿态估计、旋转框检测、图像分类
- **结果可视化**：自动生成 PR 曲线、类别性能分析图等

---

## 🔧 环境要求

- Python >= 3.8
- PyTorch >= 1.8.0
- CUDA（推荐，用于 GPU 加速训练）

---

## 📦 安装依赖

```bash
pip install -r requirements.txt
```

或使用 pip 直接安装 ultralytics：

```bash
pip install ultralytics
```

---

## 🚀 快速开始

### 1. 模型训练

```bash
python MyTrain.py
```

或使用 YOLO CLI：

```bash
yolo detect train data=your_dataset.yaml model=yolo11n.pt epochs=100
```

### 2. 模型预测

```bash
python MyPredict.py
```

### 3. 模型评估

```bash
python test.py
```

---

## 📊 核心指标

| 指标          | 说明                       |
| ------------- | -------------------------- |
| mAP50         | IoU=0.50 时的平均精度      |
| mAP50-95      | IoU=0.50~0.95 的平均精度   |
| Precision     | 精确率                     |
| Recall        | 召回率                     |

---

## 🧠 模型权重

| 模型文件           | 任务类型     | 大小   |
| ------------------ | ------------ | ------ |
| `yolo11n.pt`       | 目标检测     | 5.4 MB |
| `yolo11n-seg.pt`   | 实例分割     | 5.9 MB |
| `yolo11n-pose.pt`  | 姿态估计     | 5.8 MB |
| `yolo11n-obb.pt`   | 旋转框检测   | 5.5 MB |
| `yolo11n-cls.pt`   | 图像分类     | 5.5 MB |

---

## 📝 主要脚本说明

### MyTrain.py
自定义训练脚本，配置训练参数（数据集路径、模型、轮数、批量大小等），启动 YOLO11 模型训练。

### MyPredict.py
模型预测与性能评估脚本，加载训练好的 `best.pt` 权重，在验证集上评估并输出：
- 总体 mAP、精确率、召回率
- 各类别检测性能
- 训练过程统计（从 `results.csv` 读取）

### picturejingque.py
生成 PR 曲线和精确率分析图。

---

## 📚 参考资源

- [Ultralytics 官方文档](https://docs.ultralytics.com/)
- [YOLO11 模型介绍](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)

---

## 📄 许可证

本项目基于 Ultralytics AGPL-3.0 许可证。详见 [LICENSE](LICENSE) 文件。
