# Segmentation Model Module - Viren's Task

## 🎯 Goal
Train a segmentation-based object detection model that detects objects based on **appearance only**, ensuring compatibility with customer pipeline workflows and pseudo pipeline testing.

## 📁 Module Structure

```
backend/app/detection/segmentation/
├── __init__.py           # Module exports
├── model_config.py       # Configuration classes
├── inference.py          # Inference pipeline
├── trainer.py            # Training pipeline
├── output_formatter.py   # Required output format
└── example_outputs.py    # Example outputs and documentation
```

## 📊 Supported Classes

| Class | Class ID | Status |
|-------|----------|--------|
| tree | 0 | ✅ Required |
| building | 1 | ✅ Required |
| fence | 2 | 🔄 If available in dataset |

## 🚫 What the Model Does NOT Learn

The model is specifically designed to **NOT** learn:
- ❌ Tree trunks (handled by spatial module)
- ❌ Building foundations
- ❌ Pipeline proximity
- ❌ Collision/intersection logic

This ensures the model output is usable independently of whether pipelines are real or pseudo.

## 📤 Required Output Format

```json
{
  "image_id": "img_0123",
  "objects": [
    {
      "object_id": "tree_001",
      "type": "tree",
      "confidence": 0.88,
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[x1, y1], [x2, y2], ...]]
      }
    }
  ]
}
```

## 🔧 Usage

### Training

```python
from backend.app.detection.segmentation import (
    SegmentationTrainer,
    SegmentationModelConfig,
)
from backend.app.detection.segmentation.trainer import DatasetConfig

# Configure model
model_config = SegmentationModelConfig(
    classes=["tree", "building", "fence"],
    epochs=100,
    batch_size=16,
    image_size=640,
)

# Configure dataset (coordinate with Romina)
dataset_config = DatasetConfig(
    dataset_root="./data/romina_dataset",
    class_names=["tree", "building", "fence"],
)

# Train
trainer = SegmentationTrainer(model_config, dataset_config)
results = trainer.train()

# Export model
trainer.export_model("./models/segmentation_best.pt")
```

### Inference

```python
from backend.app.detection.segmentation import SegmentationInference

# Load model
inference = SegmentationInference(
    model_path="./models/segmentation_best.pt"
)

# Run prediction
output = inference.predict("image.jpg")

# Save in required format
output.save_json("detections.json")

# Access specific object types
trees = output.trees
buildings = output.buildings
```

### Using with Strategy Pattern

```python
from backend.app.detection.strategies import SegmentationStrategy

# Create strategy
strategy = SegmentationStrategy(model_path="./models/segmentation_best.pt")

# Detect
result = strategy.detect("image.jpg", prompts=["tree", "building"])

# Get formatted output
output = strategy.get_formatted_output("image.jpg")
```

## 📋 Coordination Requirements

### With Romina (Dataset)
- [ ] Validate annotation format (YOLO/COCO)
- [ ] Confirm train/validation split
- [ ] Align class labels

### With Shavari (Intersection)
- [ ] Confirm required attributes for intersection calculation
- [ ] Validate polygon format compatibility
- [ ] Test with intersection module

## 📦 Deliverables Checklist

- [x] Model configuration (`model_config.py`)
- [x] Training pipeline (`trainer.py`)
- [x] Inference pipeline (`inference.py`)
- [x] Output formatter with required format (`output_formatter.py`)
- [x] Example outputs documentation (`example_outputs.py`)
- [x] Strategy integration (`segmentation_strategy.py`)
- [ ] Trained model (waiting for Romina's dataset)
- [ ] Example outputs on real data
- [ ] Model behavior summary

## 🏃 Next Steps

1. **Monday**: Receive dataset from Romina
2. **Validate**: Check annotation format and class labels
3. **Prepare**: Create data.yaml and directory structure
4. **Train**: Fine-tune YOLOv8-seg on dataset
5. **Evaluate**: Check mask quality and boundaries
6. **Export**: Save best model
7. **Test**: Run on sample images
8. **Document**: Generate example outputs

## 📝 Training Focus (as per guidelines)

Training emphasizes:
1. **Stable masks** - Consistent segmentation across frames
2. **Clean boundaries** - Well-defined object edges
3. **Generalization** - Works on different image conditions
