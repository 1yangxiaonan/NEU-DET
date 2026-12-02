# NEU-DET 钢材表面缺陷检测

基于深度学习的钢材表面缺陷自动检测系统，使用 NEU-DET 数据集训练多种 CNN 架构模型（CustomCNN、ResNet 迁移学习、带残差连接的 CNN），并通过 Flask 提供在线推理服务。

## 缺陷类别（6 类）

| 类别 | 说明 |
|------|------|
| crazing | 裂纹 |
| inclusion | 夹杂 |
| patches | 斑块 |
| pitted_surface | 点蚀 |
| rolled-in_scale | 滚鳞 |
| scratches | 划痕 |

## 项目结构

```
NEU-DET/
├── app.py                 # Flask 推理服务入口
├── app_simple.py          # 简化版推理服务
├── train.py               # 一键训练（三个模型同时训练）
├── train_simple.py        # 单模型训练脚本
├── trainer.py             # 训练/测试核心逻辑
├── models.py              # 模型定义（CustomCNN / ResNetTransferLearning / CNNWithResidual）
├── data.py                # 数据加载、预处理、增强
├── utils.py               # 工具函数（种子、混淆矩阵、分类报告等）
├── gradcam.py             # Grad-CAM 可解释性分析
├── generate_charts.py     # 实验图表生成
├── visualization.py       # 数据可视化
├── requirements.txt       # Python 依赖
├── templates/
│   └── index.html         # 前端页面
├── train/                 # 训练集（1800 张）
│   ├── images/            # 按类别分目录存放 .jpg
│   └── annotations/       # PASCAL VOC 格式 .xml 标注
├── validation/            # 验证集（721 张）
└── results/               # 实验结果
    ├── CustomCNN/         # 各模型权重、混淆矩阵、训练曲线
    ├── ResNetTransferLearning/
    ├── CNNWithResidual/
    ├── gradcam/           # Grad-CAM 热力图
    └── *.png              # 综合实验图表
```

## 环境配置

```bash
# 克隆仓库
git clone https://github.com/1yangxiaonan/NEU-DET.git
cd NEU-DET

# 创建虚拟环境并安装依赖
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

依赖清单：torch、torchvision、flask、flask-cors、numpy、pandas、matplotlib、seaborn、scikit-learn、pillow、tqdm。

## 数据集

本仓库已包含 NEU-DET 数据集，按 8:1:1 划分训练集 / 验证集 / 测试集：

- **train/images/**：6 个子目录，每个 300 张，共 1800 张 JPG
- **train/annotations/**：对应的 XML 标注
- **validation/**：验证集图片

> NEU-DET 原始来源：[Northeastern University 数据挖掘与智能计算实验室](http://faculty.neu.edu.cn/yunhyan/NEU_surface_defects_database.html)

## 训练

```bash
# 训练所有三个模型（CustomCNN、ResNetTransferLearning、CNNWithResidual）
python train.py
```

默认超参数：

| 参数 | 值 |
|------|----|
| batch_size | 32 |
| epochs | 10 |
| learning_rate | 1e-4 |
| weight_decay | 1e-4 |
| optimizer | Adam |
| early stopping patience | 5 |

训练完成后每个模型会在 `results/<ModelName>/` 下生成：
- `best_model.pth` —— 最佳权重
- `<ModelName>_final.pth` —— 最终权重
- `<ModelName>_training_curves.png` —— 训练/验证曲线
- `<ModelName>_confusion_matrix.png` —— 混淆矩阵
- `<ModelName>_classification_report.txt` —— 分类报告

## 推理服务

```bash
# 启动 Flask 服务（默认使用 ResNet 迁移学习模型）
python app.py
```

浏览器打开 `http://127.0.0.1:5000`，上传一张钢材图片即可获得 6 类缺陷预测概率。

API 接口：

- `POST /predict` —— 单图预测（multipart/form-data）
- `POST /batch-predict` —— 批量预测
- `GET /health` —— 健康检查

## 可解释性分析

```bash
# 对指定图片生成 Grad-CAM 热力图
python gradcam.py --model results/ResNetTransferLearning/best_model.pth --image path/to/image.jpg
```

## 实验结果

### 综合对比

<img src="results/model_comparison_bar.png" width="600" />

### 类别分布与缺陷样例

<img src="results/class_distribution.png" width="400" /> <img src="results/defect_examples.png" width="400" />

### 架构与流程

<img src="results/system_architecture.png" width="400" /> <img src="results/data_processing_flow.png" width="400" />

### Grad-CAM 可解释性

<img src="results/gradcam/gradcam_result.png" width="600" />

### 消融实验

<img src="results/bn_ablation.png" width="300" /> <img src="results/residual_ablation.png" width="300" />

## 模型架构

- **CustomCNN**：四层卷积 + Dropout + FC，纯自定义网络
- **ResNetTransferLearning**：ResNet 预训练迁移学习，冻结底层微调顶层
- **CNNWithResidual**：带残差连接的自定义 CNN

## 许可证

本项目仅供学习与科研使用。
