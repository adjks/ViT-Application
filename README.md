# ProjectCode ViT Wrapper

## Main interface

All public imports are exposed from:

```python
from vit_project.models import (
    ViTClassifier,
    build_vit_classifier,
    load_vit_image_processor,
)
```

### `build_vit_classifier`

Location:

- `vit_project/models/vit_classifier.py`

Purpose:

- main model entry point for most teammates
- builds a ViT classifier from a Hugging Face checkpoint or a local `ViTConfig`

Example:

```python
from vit_project.models import build_vit_classifier

model = build_vit_classifier(
    checkpoint="google/vit-base-patch16-224-in21k",
    num_classes=10,
)
```

### `ViTClassifier`

Location:

- `vit_project/models/vit_classifier.py`

Purpose:

- thin wrapper around `transformers.ViTForImageClassification`

Common usage:

```python
outputs = model(
    pixel_values=batch["pixel_values"],
    labels=batch.get("labels"),
    output_hidden_states=True,
    output_attentions=False,
    interpolate_pos_encoding=True,
)
```

Common outputs:

- `outputs.logits`
- `outputs.loss`
- `outputs.hidden_states`
- `outputs.attentions`

### `load_vit_image_processor`

Location:

- `vit_project/models/vit_classifier.py`

Purpose:

- loads the matching Hugging Face image processor for resize, normalization, and tensor formatting

Example:

```python
from vit_project.models import load_vit_image_processor

processor = load_vit_image_processor("google/vit-base-patch16-224-in21k")
```

## How different teammates should use this

### For the data pipeline teammate

Use the processor to produce `pixel_values` tensors aligned with the checkpoint:

```python
from PIL import Image
from vit_project.models import load_vit_image_processor

processor = load_vit_image_processor("google/vit-base-patch16-224-in21k")

image = Image.open("example.jpg").convert("RGB")
inputs = processor(image, return_tensors="pt")
pixel_values = inputs["pixel_values"]
```

Expected input shape:

- `(batch_size, 3, height, width)`

### For the training teammate

Use the wrapper directly in the training loop:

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

### For the evaluation teammate

Use `outputs.logits` for metrics:

```python
pred_labels = outputs.logits.argmax(dim=-1)
```

If interpretability work needs hidden states or attentions:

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
