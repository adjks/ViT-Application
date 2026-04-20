# ProjectCode ViT 封装说明

## Project layout

- `vit_project/models/`: stable model API
- `vit_project/config/`: experiment config loading
- `vit_project/train/`: training pipeline internals
- `vit_project/eval/`: evaluation helpers
- `artifacts/`: local-only runtime outputs, datasets, and checkpoints

## Training

Existing entry points still work:

```bash
python train.py --config configs/cifar100_vit.yaml
```

Common imports also remain stable:

```python
from config import load_experiment_config
from train import build_model_from_config, parse_args
from vit_project.models import build_vit_classifier
```

## Main interface

对外公开接口统一从这里导入：

```python
from vit_project.models import (
    ViTClassifier,
    build_vit_classifier,
    load_vit_image_processor,
)
```

### `build_vit_classifier`

位置：

- `vit_project/models/vit_classifier.py`

作用：

- 大多数同学使用的主入口
- 从 Hugging Face checkpoint 或本地 `ViTConfig` 构建 ViT 分类模型

示例：

```python
from vit_project.models import build_vit_classifier

model = build_vit_classifier(
    checkpoint="google/vit-base-patch16-224-in21k",
    num_classes=10,
)
```

### `ViTClassifier`

位置：

- `vit_project/models/vit_classifier.py`

作用：

- 对 `transformers.ViTForImageClassification` 的轻量封装

常见调用方式：

```python
outputs = model(
    pixel_values=batch["pixel_values"],
    labels=batch.get("labels"),
    output_hidden_states=True,
    output_attentions=False,
    interpolate_pos_encoding=True,
)
```

常见输出：

- `outputs.logits`
- `outputs.loss`
- `outputs.hidden_states`
- `outputs.attentions`

### `load_vit_image_processor`

位置：

- `vit_project/models/vit_classifier.py`

作用：

- 加载与 checkpoint 对应的 Hugging Face image processor，用于 resize、normalize 和 tensor 化

示例：

```python
from vit_project.models import load_vit_image_processor

processor = load_vit_image_processor("google/vit-base-patch16-224-in21k")
```

## How different teammates should use this

### 给数据处理同学

使用 processor 生成与 checkpoint 对齐的 `pixel_values`：

```python
from PIL import Image
from vit_project.models import load_vit_image_processor

processor = load_vit_image_processor("google/vit-base-patch16-224-in21k")

image = Image.open("example.jpg").convert("RGB")
inputs = processor(image, return_tensors="pt")
pixel_values = inputs["pixel_values"]
```

模型期望输入 shape：

- `(batch_size, 3, height, width)`

### 给训练同学

训练循环里可以直接使用这个封装：

```python
import torch
from vit_project.models import build_vit_classifier

model = build_vit_classifier(
    checkpoint="google/vit-base-patch16-224-in21k",
    num_classes=10,
)

batch = {
    "pixel_values": torch.randn(4, 3, 224, 224),
    "labels": torch.tensor([0, 1, 2, 3]),
}

outputs = model(
    pixel_values=batch["pixel_values"],
    labels=batch["labels"],
)

loss = outputs.loss
logits = outputs.logits
```

### 给评估同学

使用 `outputs.logits` 做指标计算：

```python
pred_labels = outputs.logits.argmax(dim=-1)
```

如果可解释性分析需要 hidden states 或 attentions：

```python
outputs = model(
    pixel_values=batch["pixel_values"],
    output_hidden_states=True,
    output_attentions=True,
)
```

## Minimal smoke-test example

```python
import torch
from vit_project.models import build_vit_classifier

model = build_vit_classifier(
    checkpoint="google/vit-base-patch16-224-in21k",
    num_classes=10,
)

pixel_values = torch.randn(2, 3, 224, 224)
labels = torch.tensor([1, 3])

outputs = model(
    pixel_values=pixel_values,
    labels=labels,
    interpolate_pos_encoding=False,
)

print(outputs.logits.shape)  # torch.Size([2, 10])
print(outputs.loss.item())
```
