# Detection Module - Technical Report

## Overview

This module detects objects (obstacles, structures, vegetation) in aerial/satellite imagery for power line risk assessment.

**Key Principle:** AI detects objects → Deterministic logic calculates risk (no AI inference for safety decisions)

---

## 🆕 Segmentation Model (Viren's Module)

### Goal
Train a segmentation-based object detection model for:
- **Trees** (canopy/crown from aerial view)
- **Buildings** (rooftops)
- **Fences** (if available)

### Scope Constraints
The model learns **ONLY object appearance**. It does NOT learn:
- ❌ Tree trunks (calculated by spatial module from canopy centroid)
- ❌ Building foundations
- ❌ Pipeline proximity
- ❌ Collision logic

### Required Output Format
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
        "coordinates": [[[x1,y1], [x2,y2], ...]]
      }
    }
  ]
}
```

### Module Location
```
backend/app/detection/segmentation/
├── model_config.py       # Configuration
├── inference.py          # Inference pipeline
├── trainer.py            # Training pipeline
├── output_formatter.py   # Output formatting
└── README.md             # Documentation
```

### Coordination
- **Romina**: Dataset (starting Monday) - validate format, split, labels
- **Shavari**: Intersection calculation - confirm required attributes

---

## Problem Statement

We need to detect static physical objects in aerial images that could pose risks to power line corridors. The detected objects will later be intersected with road buffers for spatial risk analysis.

---

## Approach & Results

### Models Tested

| Model | Precision | Recall | F1 Score | Notes |
|-------|-----------|--------|----------|-------|
| **Edge Detection** ★ | 0.6667 | 0.5508 | **0.6032** | Best performer |
| Classical CV | 0.6449 | 0.5180 | 0.5745 | Good balance |
| YOLO v8 | 0.0092 | 0.0066 | 0.0076 | Failed - trained on ground images |
| Contour Detection | 0.0097 | 0.1475 | 0.0182 | Too many false positives |

### Why YOLO Failed

YOLO is trained on **COCO dataset** (cars, people, dogs at ground level). Aerial/satellite images have:
- Different perspective (top-down vs eye-level)
- Different scale (objects appear much smaller)
- Different object types (trees from above look different than from side)

### Why Edge Detection Works

1. **Structures have distinct edges** - Buildings, poles, vehicles create strong edge responses
2. **Top-down view is consistent** - Objects maintain similar appearance regardless of lighting angle
3. **Simple & interpretable** - Easy to debug and tune parameters

---

## Algorithm Steps

```
Input Image
    ↓
[1] Grayscale Conversion
    ↓
[2] CLAHE Enhancement (improves contrast in shadows)
    ↓
[3] Gaussian Blur (reduces noise)
    ↓
[4] Canny Edge Detection (finds object boundaries)
    ↓
[5] Morphological Closing (connects fragmented edges)
    ↓
[6] Contour Extraction (identifies individual objects)
    ↓
[7] Filter by Area (removes noise < 100px)
    ↓
Output: Bounding boxes + confidence scores
```

---

## Confusion Matrix (Best Model: Edge Detection)

```
                    Predicted
                  Positive  Negative
Actual Positive     168       137      (FN: missed objects)
Actual Negative      84        -       (FP: false alarms)

TP = 168  |  FP = 84  |  FN = 137
Precision = 66.67%  |  Recall = 55.08%  |  F1 = 60.32%
```

**Interpretation:**
- We correctly detect **66.67%** of our predictions (precision)
- We find **55.08%** of actual objects (recall)
- F1 balances both at **60.32%**

---

## Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `canny_low` | 50 | Lower edge threshold |
| `canny_high` | 150 | Upper edge threshold |
| `min_area` | 100 px | Filter noise (small detections) |
| `clahe_clip` | 2.0 | Contrast limit |
| `kernel_size` | 5×5 | Morphological operations |

---

## Output Format

Each detection outputs:
```json
{
  "bbox": [x, y, width, height],
  "area": 1250,
  "confidence": 0.72,
  "category": "obstacle"
}
```

This format is ready for spatial intersection with road corridor buffers.

---

## File Structure

```
backend/app/detection/
├── simple_detector.py    # Main detection code (clean, debuggable)
├── segmentation/         # 🆕 Viren's segmentation module
│   ├── model_config.py   # Model configuration
│   ├── inference.py      # Inference pipeline
│   ├── trainer.py        # Training pipeline
│   ├── output_formatter.py # Required output format
│   └── example_outputs.py # Example outputs
├── strategies/           # Alternative detection methods
│   ├── segmentation_strategy.py  # 🆕 Segmentation strategy
│   ├── hybrid_strategy.py
│   └── aerial_hybrid.py
└── preprocessing/        # Image enhancement utilities
```

---

## How to Run

```python
from backend.app.detection.simple_detector import run_detection

# Single image
detections = run_detection("data/images/image_01.png")
print(f"Found {len(detections)} objects")

# Evaluate
from backend.app.detection.simple_detector import evaluate
metrics = evaluate(detections, ground_truth)
print(f"F1 Score: {metrics['f1_score']}")
```

---

## Future Improvements

1. **✅ Segmentation Model (In Progress)** - Viren's fine-tuned model for trees/buildings/fences
2. **Train custom YOLO on aerial data** - Would significantly improve accuracy
3. **Add SAM for mask refinement** - Better object boundaries
4. **Ensemble methods** - Combine edge + classical CV for higher recall

---

## Summary

- **Best Current Model:** Edge Detection (F1: 0.6032)
- **🆕 In Development:** Segmentation model for tree/building/fence detection
- **Approach:** Classical CV + Fine-tuned segmentation for aerial imagery
- **Trade-off:** Moderate precision/recall, but reliable and interpretable
- **Output:** Ready for spatial risk analysis pipeline (compatible with real/pseudo pipelines)


