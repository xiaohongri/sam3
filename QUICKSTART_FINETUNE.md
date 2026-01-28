# Quick Start: Fine-tuning SAM 3

This is a quick start guide for fine-tuning SAM 3 on your custom dataset. For a comprehensive Chinese guide, see [README_FINETUNE_CN.md](README_FINETUNE_CN.md).

## Prerequisites

1. Install SAM 3 with training dependencies:
```bash
pip install -e ".[train]"
```

2. Prepare your dataset in COCO format:
```
your_dataset/
├── train/
│   ├── images/
│   └── annotations.json
└── val/
    ├── images/
    └── annotations.json
```

## Configuration

1. Copy the example configuration:
```bash
cp sam3/train/configs/custom/custom_finetune_example.yaml sam3/train/configs/custom/my_finetune.yaml
```

2. Edit the configuration file and update the paths:
```yaml
paths:
  dataset_root: /path/to/your/dataset
  experiment_log_dir: /path/to/logs
  bpe_path: sam3/assets/bpe_simple_vocab_16e6.txt.gz  # Relative to repository root
```

3. Adjust training parameters based on your needs (see config file for details):
```yaml
scratch:
  train_batch_size: 2      # Batch size (adjust based on GPU memory)
  lr_scale: 0.1            # Learning rate scale for fine-tuning
  wd: 0.1                  # Weight decay

trainer:
  max_epochs: 10           # Number of training epochs

launcher:
  gpus_per_node: 1         # Number of GPUs to use
```

## Training

### Local Single GPU
```bash
python sam3/train/train.py \
    -c configs/custom/my_finetune.yaml \
    --use-cluster 0 \
    --num-gpus 1
```

### Local Multi-GPU
```bash
python sam3/train/train.py \
    -c configs/custom/my_finetune.yaml \
    --use-cluster 0 \
    --num-gpus 4
```

### Monitor Training
```bash
tensorboard --logdir /path/to/logs/tensorboard
```

## Evaluation

To evaluate your fine-tuned model:

1. Run evaluation with checkpoint:
```bash
python sam3/train/train.py \
    -c configs/custom/my_finetune.yaml \
    trainer.mode=val \
    trainer.checkpoint.resume=/path/to/checkpoint.pth
```

## Using the Fine-tuned Model

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from PIL import Image

# Load fine-tuned model
model = build_sam3_image_model(checkpoint="/path/to/checkpoint.pth")
processor = Sam3Processor(model)

# Inference
image = Image.open("test.jpg")
inference_state = processor.set_image(image)
output = processor.set_text_prompt(state=inference_state, prompt="your class")

masks = output["masks"]
boxes = output["boxes"]
scores = output["scores"]
```

## Common Issues

### Out of Memory
- Reduce batch size in config: `scratch.train_batch_size: 1`
- Enable mixed precision: `optim.amp.enabled: True`
- Reduce image resolution: `scratch.resolution: 768`

### Training Not Converging
- Lower learning rate scale: `scratch.lr_scale: 0.05`
- Increase warmup: `scratch.scheduler_warmup: 40`
- Check data quality

### Resume Training
```bash
python sam3/train/train.py \
    -c configs/custom/my_finetune.yaml \
    trainer.checkpoint.resume=/path/to/checkpoint.pth
```

## Additional Resources

- Full training documentation: [README_TRAIN.md](README_TRAIN.md)
- Chinese fine-tuning guide: [README_FINETUNE_CN.md](README_FINETUNE_CN.md)
- Example configs: `sam3/train/configs/`
- Example notebooks: `examples/`
