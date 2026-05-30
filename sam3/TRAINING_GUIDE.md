# SAM3 训练指南

## 目录
- [概述](#概述)
- [环境准备](#环境准备)
- [数据集准备](#数据集准备)
- [配置文件说明](#配置文件说明)
- [单机多卡训练](#单机多卡训练)
- [多机多卡训练（Slurm 集群）](#多机多卡训练 slurm 集群)
- [自定义数据集微调](#自定义数据集微调)
- [常见问题](#常见问题)

---

## 概述

SAM3 (Segment Anything Model 3) 是 Meta 发布的最新图像分割模型。本指南将帮助您完成 SAM3 模型的训练和微调。

### 主要特性
- 支持图像和视频分割
- 支持文本提示
- 支持边界框和点提示
- 分布式训练支持（单机多卡、多机多卡）
- 混合精度训练（AMP）

---

## 环境准备

### 系统要求
- Python >= 3.8
- PyTorch >= 2.0
- CUDA >= 11.7 (推荐使用 GPU 训练)
- 至少 16GB GPU 内存（推荐 24GB+）

### 安装依赖

```bash
# 克隆仓库
git clone https://github.com/facebookresearch/sam3.git
cd sam3

# 安装依赖
pip install -e .

# 安装额外训练依赖
pip install hydra-core omegaconf submitit iopath fvcore tensorboard tqdm
```

---

## 数据集准备

### COCO 格式数据集

SAM3 使用 COCO 格式的数据集。您的数据集应包含以下结构：

```
dataset_root/
├── train/
│   ├── images/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── annotations.json
└── val/
    ├── images/
    │   ├── img1.jpg
    │   ├── img2.jpg
    │   └── ...
    └── annotations.json
```

### annotations.json 格式示例

```json
{
  "images": [
    {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480},
    {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 480}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "segmentation": {...},
      "area": 1000,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "object_class_1"},
    {"id": 2, "name": "object_class_2"}
  ]
}
```

---

## 配置文件说明

配置文件位于 `sam3/train/configs/` 目录下。主要配置项包括：

### 路径配置
```yaml
paths:
  dataset_root: /path/to/your/dataset  # 数据集根目录
  experiment_log_dir: /path/to/logs    # 实验日志目录
  bpe_path: sam3/assets/bpe_simple_vocab_16e6.txt.gz
```

### 训练参数
```yaml
scratch:
  resolution: 1008           # 输入图像分辨率
  train_batch_size: 1        # 每 GPU 批次大小
  gradient_accumulation_steps: 1  # 梯度累积步数
  num_train_workers: 4       # 数据加载工作进程数
  max_epochs: 10             # 训练轮数
  
  # 学习率配置
  lr_scale: 0.1
  lr_transformer: ${times:8e-4,${scratch.lr_scale}}
  lr_vision_backbone: ${times:2.5e-4,${scratch.lr_scale}}
  lr_language_backbone: ${times:5e-5,${scratch.lr_scale}}
```

### 分布式训练配置
```yaml
launcher:
  num_nodes: 1          # 节点数
  gpus_per_node: 4      # 每节点 GPU 数

trainer:
  distributed:
    backend: nccl       # 分布式后端（CUDA 使用 nccl）
    find_unused_parameters: True
```

---

## 单机多卡训练

### 单卡训练

```bash
cd sam3

# 修改配置文件中的路径
# 编辑 configs/custom/custom_finetune_example.yaml
# 设置 paths.dataset_root 和 paths.experiment_log_dir

python train_sam3.py \
  --config configs/custom/custom_finetune_example.yaml \
  --num-gpus 1
```

### 多卡训练（推荐）

```bash
# 4 卡训练
python train_sam3.py \
  --config configs/custom/custom_finetune_example.yaml \
  --num-gpus 4

# 8 卡训练
python train_sam3.py \
  --config configs/custom/custom_finetune_example.yaml \
  --num-gpus 8
```

### 关键配置调整

对于多卡训练，请确保在配置文件中设置：

```yaml
launcher:
  num_nodes: 1
  gpus_per_node: 4  # 改为你的 GPU 数量

scratch:
  train_batch_size: 1  # 每 GPU 的批次大小
  # 总批次大小 = train_batch_size * gpus_per_node * gradient_accumulation_steps
```

### 使用梯度累积模拟更大批次

如果 GPU 内存有限，可以使用梯度累积：

```yaml
scratch:
  train_batch_size: 1
  gradient_accumulation_steps: 4  # 模拟 4 倍批次大小
```

---

## 多机多卡训练（Slurm 集群）

### Slurm 配置

```yaml
submitit:
  use_cluster: True
  partition: your_partition  # 替换为你的分区名
  account: your_account      # 可选
  timeout_hour: 24
  cpus_per_task: 4
  gpus_per_node: 8
  
launcher:
  num_nodes: 2    # 节点数量
  gpus_per_node: 8  # 每节点 GPU 数
```

### 启动命令

```bash
# 2 节点，每节点 8 卡（共 16 卡）
python train_sam3.py \
  --config configs/custom/custom_finetune_example.yaml \
  --num-gpus 8 \
  --num-nodes 2 \
  --use-cluster 1 \
  --partition <your_partition> \
  --account <your_account>
```

### Slurm 脚本示例

如果您想直接使用 Slurm 脚本：

```bash
#!/bin/bash
#SBATCH --job-name=sam3_train
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=sam3_train_%j.out

# 加载模块
module load cuda/11.7
module load python/3.9

# 激活虚拟环境
source /path/to/venv/bin/activate

# 运行训练
python train_sam3.py \
  --config configs/custom/custom_finetune_example.yaml \
  --num-gpus 8 \
  --num-nodes 2
```

---

## 自定义数据集微调

### 步骤 1: 准备数据集

将您的数据集转换为 COCO 格式，并放置在指定目录。

### 步骤 2: 修改配置文件

复制示例配置文件：

```bash
cp sam3/train/configs/custom/custom_finetune_example.yaml \
   sam3/train/configs/custom/my_custom_dataset.yaml
```

编辑 `my_custom_dataset.yaml`：

```yaml
paths:
  dataset_root: /path/to/my/dataset
  experiment_log_dir: /path/to/my/logs

custom_train:
  # 根据您的数据集调整变换参数
  train_transforms:
    # ...

scratch:
  # 根据数据集大小调整
  max_epochs: 20
  target_epoch_size: 1500
  
  # 根据 GPU 内存调整
  train_batch_size: 2  # 如果内存充足可以增加
  gradient_accumulation_steps: 2

trainer:
  max_epochs: 20
  val_epoch_freq: 2  # 每 2 个 epoch 验证一次
```

### 步骤 3: 启动训练

```bash
python train_sam3.py \
  --config configs/custom/my_custom_dataset.yaml \
  --num-gpus 4
```

### 步骤 4: 监控训练

查看 TensorBoard 日志：

```bash
tensorboard --logdir /path/to/my/logs/tensorboard
```

---

## 常见问题

### Q1: CUDA 内存不足

**解决方案：**
1. 减小 `train_batch_size`
2. 增加 `gradient_accumulation_steps`
3. 启用混合精度训练（已默认启用）
4. 减小 `resolution`（例如从 1008 改为 512）

```yaml
scratch:
  train_batch_size: 1
  gradient_accumulation_steps: 8
  resolution: 512
```

### Q2: 训练速度慢

**解决方案：**
1. 增加 `num_train_workers`（根据 CPU 核心数）
2. 启用 `use_caching: True`（如果内存充足）
3. 使用更多 GPU
4. 确保使用 NCCL 后端进行分布式训练

### Q3: 分布式训练初始化失败

**解决方案：**
1. 检查防火墙设置，确保端口可访问
2. 尝试不同的端口范围：
```yaml
submitit:
  port_range: [20000, 30000]
```
3. 设置 `find_unused_parameters: True`

### Q4: 如何恢复训练

训练会自动保存检查点。要恢复训练，只需重新运行相同的命令，训练会从最近的检查点自动恢复。

手动指定恢复检查点：

```yaml
trainer:
  checkpoint:
    resume_from: /path/to/checkpoint.pt
```

### Q5: 如何评估模型

训练完成后，使用评估配置进行评测：

```bash
python train_sam3.py \
  --config configs/custom/my_custom_dataset.yaml \
  --mode val \
  --checkpoint /path/to/checkpoint.pt
```

---

## 高级配置

### 启用分割掩码训练

```yaml
scratch:
  enable_segmentation: True
  
  collate_fn:
    with_seg_masks: True
  
  loss:
    loss_fns_find:
      # ... 其他损失
      - _target_: sam3.train.loss.loss_fns.Masks
        focal_alpha: 0.25
        focal_gamma: 2.0
        weight_dict:
          loss_mask: 200.0
          loss_dice: 10.0
```

### 使用预训练权重

模型会自动从 HuggingFace 下载预训练权重。如果要使用本地权重：

```yaml
trainer:
  model:
    _target_: sam3.model_builder.build_sam3_image_model
    checkpoint_path: /path/to/sam3.pt
    load_from_HF: False
```

### Weights & Biases 日志记录

```yaml
trainer:
  logging:
    wandb_writer:
      _target_: sam3.train.utils.logger.make_wandb_logger
      project: sam3_finetune
      entity: your_username
      name: experiment_1
```

---

## 参考资源

- [SAM3 官方论文](https://arxiv.org/abs/xxxx.xxxxx)
- [HuggingFace 模型页面](https://huggingface.co/facebook/sam3)
- [COCO 数据集格式](https://cocodataset.org/#format-data)
- [PyTorch 分布式训练文档](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)

---

## 许可证

本项目遵循 Meta 的开源许可证。详情请参阅 LICENSE 文件。
