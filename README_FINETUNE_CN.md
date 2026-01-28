# SAM 3 微调指南 (Fine-tuning Guide)

本指南将详细介绍如何微调（fine-tune）SAM 3 模型以适应您的自定义数据集。

## 目录

1. [环境准备](#环境准备)
2. [数据准备](#数据准备)
3. [配置文件准备](#配置文件准备)
4. [开始微调](#开始微调)
5. [监控训练过程](#监控训练过程)
6. [评估模型](#评估模型)
7. [使用微调后的模型](#使用微调后的模型)
8. [常见问题](#常见问题)

## 环境准备

### 1. 安装依赖

首先，确保您已经安装了基础的 SAM 3 环境。如果还没有，请按照以下步骤操作：

```bash
# 创建 conda 环境
conda create -n sam3 python=3.12
conda activate sam3

# 安装 PyTorch (CUDA 12.6)
pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# 克隆仓库
git clone https://github.com/facebookresearch/sam3.git
cd sam3

# 安装训练依赖
pip install -e ".[train]"
```

### 2. 获取预训练模型

在微调之前，您需要获得 SAM 3 的预训练模型权重。请访问 [SAM 3 Hugging Face 仓库](https://huggingface.co/facebook/sam3) 申请访问权限。

获得权限后，登录 Hugging Face：

```bash
pip install huggingface_hub
huggingface-cli login
```

## 数据准备

SAM 3 支持多种数据格式。下面介绍两种常用的数据准备方式：

### 方式 1: COCO 格式

如果您的数据集是 COCO 格式，需要包含以下结构：

```
your_dataset/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── annotations.json
├── val/
│   ├── images/
│   └── annotations.json
└── test/
    ├── images/
    └── annotations.json
```

COCO 格式的 `annotations.json` 应包含：
- `images`: 图像列表，包含 id, file_name, width, height
- `annotations`: 标注列表，包含 id, image_id, category_id, bbox, segmentation, area
- `categories`: 类别列表，包含 id, name

### 方式 2: Roboflow 格式

Roboflow 格式是另一种常用格式。目录结构如下：

```
roboflow_dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 数据集示例

以下是一个简单的 COCO 格式标注示例：

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image1.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 100, 200, 150],
      "segmentation": [[100, 100, 300, 100, 300, 250, 100, 250]],
      "area": 30000
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "person"
    }
  ]
}
```

## 配置文件准备

SAM 3 使用 Hydra 配置系统来管理训练参数。您需要创建一个配置文件来指定训练设置。

### 创建自定义配置文件

SAM 3 提供了一个完整的配置示例 `sam3/train/configs/custom/custom_finetune_example.yaml`，您可以直接复制并修改它。

以下是一个简化的配置示例（**注意：这是简化版本，实际使用请参考 `custom_finetune_example.yaml` 文件**）：

```yaml
# @package _global_
# 注意：这是简化的示例配置，用于理解基本概念
# 实际使用请参考 sam3/train/configs/custom/custom_finetune_example.yaml

defaults:
  - _self_

# 路径配置
paths:
  dataset_root: /path/to/your/dataset
  experiment_log_dir: /path/to/logs
  bpe_path: sam3/assets/bpe_simple_vocab_16e6.txt.gz

# 训练参数（简化示例）
# 实际配置中这些参数分布在 scratch、trainer、optim 等不同部分
scratch:
  train_batch_size: 2  # 批次大小
  lr_scale: 0.1  # 学习率缩放因子
  wd: 0.1  # 权重衰减

trainer:
  _target_: sam3.train.trainer.Trainer
  mode: train
  max_epochs: 10  # 训练轮数
  # 更多配置参见完整示例文件

launcher:
  num_nodes: 1
  gpus_per_node: 1
  experiment_log_dir: ${paths.experiment_log_dir}

submitit:
  use_cluster: false  # false: 本地训练
  timeout_hour: 24
  cpus_per_task: 4
  port_range: [10000, 20000]
```

### 配置文件说明

#### 关键参数解释：

**注意：** 以下参数说明基于完整的配置文件 `custom_finetune_example.yaml`

1. **路径参数**
   - `dataset_root`: 数据集的根目录
   - `experiment_log_dir`: 训练日志和检查点保存位置
   - `bpe_path`: BPE 分词器词表文件路径（相对于仓库根目录）

2. **训练参数**
   - `trainer.max_epochs`: 训练轮数，建议从 10-50 开始
   - `scratch.train_batch_size`: 批次大小，根据 GPU 内存调整（1-8）
   - `scratch.lr_scale`: 学习率缩放因子，微调建议使用较小的值（0.1）
   - `scratch.wd`: 权重衰减，防止过拟合

3. **分布式参数**
   - `launcher.num_nodes`: 使用的节点数量
   - `launcher.gpus_per_node`: 每个节点的 GPU 数量
   - `submitit.use_cluster`: 是否使用集群（false 为本地训练）

## 开始微调

### 本地单 GPU 训练

```bash
cd sam3
python sam3/train/train.py \
    -c configs/custom/custom_finetune_example.yaml \
    --use-cluster 0 \
    --num-gpus 1
```

**注意：** 配置文件路径 `-c` 参数是相对于 `sam3/train/` 目录的，因为训练脚本使用 Hydra 配置模块 `sam3.train`。

### 本地多 GPU 训练

如果您有多个 GPU，可以使用以下命令进行分布式训练：

```bash
python sam3/train/train.py \
    -c configs/custom/custom_finetune_example.yaml \
    --use-cluster 0 \
    --num-gpus 4
```

### 集群训练

如果您有 SLURM 集群，可以提交训练任务：

```bash
python sam3/train/train.py \
    -c configs/custom/custom_finetune_example.yaml \
    --use-cluster 1 \
    --partition gpu_partition \
    --account your_account \
    --num-gpus 8 \
    --num-nodes 2
```

### 使用现有配置示例

SAM 3 提供了一些现成的配置示例，您可以直接使用或修改：

#### Roboflow 数据集微调
```bash
# 首先下载 Roboflow 100-VL 数据集
# 参考: https://github.com/roboflow/rf100-vl/

python sam3/train/train.py \
    -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml
```

#### ODinW 数据集微调
```bash
# 首先下载 ODinW 数据集
# 参考: https://github.com/microsoft/GLIP

python sam3/train/train.py \
    -c configs/odinw13/odinw_text_only_train.yaml
```

## 监控训练过程

### 使用 TensorBoard

训练日志会自动保存到 `experiment_log_dir` 中。您可以使用 TensorBoard 监控训练进度：

```bash
tensorboard --logdir /path/to/experiment_log_dir/tensorboard
```

然后在浏览器中打开 `http://localhost:6006` 查看训练曲线。

### 检查点保存

模型检查点会定期保存在 `experiment_log_dir/checkpoints/` 目录下：

```
experiment_log_dir/
├── config.yaml              # 原始配置
├── config_resolved.yaml     # 解析后的配置
├── checkpoints/
│   ├── checkpoint_epoch_1.pth
│   ├── checkpoint_epoch_2.pth
│   └── checkpoint_best.pth
├── tensorboard/             # TensorBoard 日志
└── logs/                    # 文本日志
```

### 训练日志

训练过程中会输出以下信息：
- Loss（损失）: 越低越好
- Learning Rate（学习率）: 会随训练调整
- GPU Memory（GPU 内存使用）
- Training Time（训练时间）

## 评估模型

### 在验证集上评估

修改配置文件，将 `trainer.mode` 设置为 `val`：

```yaml
trainer:
  mode: val  # 评估模式
  # 注意：检查点会自动从最后保存的checkpoint目录加载
  # 或者您可以使用命令行参数指定检查点
```

然后运行评估：

```bash
# 使用命令行参数指定检查点进行评估
python sam3/train/train.py \
    -c configs/custom/custom_finetune_example.yaml \
    trainer.mode=val \
    trainer.checkpoint.resume=/path/to/checkpoint.pth
```

### 使用现有评估配置

```bash
# 评估 Roboflow 数据集
python sam3/train/train.py \
    -c configs/roboflow_v100/roboflow_v100_eval.yaml

# 评估 ODinW 数据集
python sam3/train/train.py \
    -c configs/odinw13/odinw_text_only.yaml
```

## 使用微调后的模型

训练完成后，您可以加载微调后的模型进行推理：

### 图像推理

```python
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# 加载微调后的模型
model = build_sam3_image_model(checkpoint="/path/to/checkpoint.pth")
processor = Sam3Processor(model)

# 加载图像
image = Image.open("test_image.jpg")
inference_state = processor.set_image(image)

# 使用文本提示
output = processor.set_text_prompt(
    state=inference_state, 
    prompt="person"  # 您微调的类别
)

# 获取结果
masks = output["masks"]
boxes = output["boxes"]
scores = output["scores"]

# 可视化结果
import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(10, 10))
plt.imshow(image)
for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
    if score > 0.5:  # 置信度阈值
        # 显示掩码
        plt.imshow(mask, alpha=0.5)
        # 显示边界框
        x1, y1, x2, y2 = box
        plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], 'r-', linewidth=2)
        plt.text(x1, y1, f"{score:.2f}", color='white', 
                bbox=dict(facecolor='red', alpha=0.5))
plt.axis('off')
plt.savefig("result.png")
```

### 视频推理

```python
from sam3.model_builder import build_sam3_video_predictor

# 加载微调后的视频模型
video_predictor = build_sam3_video_predictor(
    checkpoint="/path/to/checkpoint.pth"
)

# 开始视频会话
response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path="/path/to/video.mp4",
    )
)

# 添加文本提示
response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0,
        text="person",  # 您微调的类别
    )
)

# 获取输出
output = response["outputs"]
```

## 常见问题

### 1. 内存不足（Out of Memory）

**问题**: 训练时出现 CUDA out of memory 错误

**解决方案**:
- 减小批次大小（在配置文件中修改 `scratch.train_batch_size`）
- 启用混合精度训练（`optim.amp.enabled: true`）
- 减小图像分辨率（修改 `scratch.resolution`）
- 使用梯度累积

```yaml
scratch:
  train_batch_size: 1  # 减小批次大小
  gradient_accumulation_steps: 4  # 累积 4 步后更新
  resolution: 768  # 减小分辨率（从 1008 降低）
```

### 2. 训练不收敛

**问题**: Loss 不下降或训练不稳定

**解决方案**:
- 降低学习率（在配置文件中修改 `scratch.lr_scale`，例如从 0.1 降到 0.05）
- 增加预热步数（`scratch.scheduler_warmup`）
- 检查数据标注质量
- 增加训练轮数（`trainer.max_epochs`）

### 3. 过拟合

**问题**: 训练集 Loss 下降但验证集 Loss 上升

**解决方案**:
- 增加数据增强
- 增加权重衰减（`scratch.wd`）
- 使用更多训练数据
- 提前停止训练

### 4. 找不到预训练模型

**问题**: 无法下载或加载预训练模型

**解决方案**:
- 确保已登录 Hugging Face: `huggingface-cli login`
- 检查是否有访问 SAM 3 模型的权限
- 手动下载模型并指定本地路径

### 5. 分布式训练错误

**问题**: 多 GPU 训练时出现通信错误

**解决方案**:
- 检查所有 GPU 是否可用: `nvidia-smi`
- 确保端口未被占用
- 设置正确的 `NCCL_DEBUG` 环境变量

```bash
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=eth0  # 根据您的网络接口调整
```

### 6. 如何从中断的训练继续

SAM 3 支持从检查点恢复训练：

```yaml
trainer:
  resume_checkpoint: /path/to/checkpoint.pth
```

或者在命令行中：

```bash
python sam3/train/train.py \
    -c configs/custom/custom_finetune_example.yaml \
    trainer.checkpoint.resume=/path/to/checkpoint.pth
```

## 高级配置

### 自定义数据增强

完整的配置文件 `custom_finetune_example.yaml` 中已经包含了数据增强配置。数据增强在 `custom_train.train_transforms` 部分定义，包括：
- 随机边界框扰动
- 随机缩放和填充
- 图像归一化

您可以参考该文件中的 transforms 部分来自定义数据增强策略。

### Few-shot 学习

如果只有少量标注数据（few-shot learning），可以参考 ODinW 配置示例：

```bash
# 10-shot 学习示例
python sam3/train/train.py -c configs/odinw13/odinw_text_only_train.yaml
```

ODinW 配置文件演示了如何使用少量样本进行训练。

## 性能优化建议

1. **使用混合精度训练**: 在配置中设置 `optim.amp.enabled: True`
2. **调整批次大小**: 修改 `scratch.train_batch_size` 找到最佳值
3. **使用数据增强**: 在 transforms 配置中启用多种增强方法
4. **学习率调度**: 配置已包含 InverseSquareRootParamScheduler
5. **梯度累积**: 设置 `scratch.gradient_accumulation_steps` 模拟更大批次

## 参考资源

- [SAM 3 论文](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)
- [SAM 3 项目主页](https://ai.meta.com/sam3)
- [训练文档](README_TRAIN.md)
- [示例笔记本](examples/)
- [Roboflow 100-VL 数据集](https://github.com/roboflow/rf100-vl/)
- [ODinW 数据集](https://github.com/microsoft/GLIP)

## 贡献与反馈

如果您在微调过程中遇到问题或有改进建议，欢迎：
- 提交 [Issue](https://github.com/facebookresearch/sam3/issues)
- 参与 [Discussions](https://github.com/facebookresearch/sam3/discussions)
- 查看 [贡献指南](CONTRIBUTING.md)

祝您微调顺利！🎉
