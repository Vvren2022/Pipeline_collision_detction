# -*- coding: utf-8 -*-
"""
Example Outputs - Segmentation Model

Demonstrates the REQUIRED output format for the segmentation model.
These examples show how the model output integrates with downstream modules.

Author: Viren
Date: January 2026
"""

import json

# ============================================================================
# REQUIRED OUTPUT FORMAT
# ============================================================================

# This is the exact format required by the task specification
# Compatible with both real pipelines and pseudo pipeline testing

EXAMPLE_OUTPUT = {
    "image_id": "img_0123",
    "objects": [
        {
            "object_id": "tree_001",
            "type": "tree",
            "confidence": 0.88,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [245.5, 312.0],
                        [258.3, 298.7],
                        [275.1, 305.2],
                        [282.0, 325.8],
                        [270.4, 342.1],
                        [251.6, 339.5],
                        [245.5, 312.0]  # Closed polygon
                    ]
                ]
            }
        },
        {
            "object_id": "tree_002",
            "type": "tree",
            "confidence": 0.92,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [420.0, 180.5],
                        [445.2, 165.3],
                        [475.8, 178.9],
                        [480.0, 210.2],
                        [455.3, 228.7],
                        [425.1, 215.4],
                        [420.0, 180.5]
                    ]
                ]
            }
        },
        {
            "object_id": "building_001",
            "type": "building",
            "confidence": 0.95,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [100.0, 400.0],
                        [200.0, 400.0],
                        [200.0, 500.0],
                        [100.0, 500.0],
                        [100.0, 400.0]
                    ]
                ]
            }
        },
        {
            "object_id": "fence_001",
            "type": "fence",
            "confidence": 0.75,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [50.0, 550.0],
                        [300.0, 550.0],
                        [300.0, 560.0],
                        [50.0, 560.0],
                        [50.0, 550.0]
                    ]
                ]
            }
        }
    ]
}

# ============================================================================
# FULL OUTPUT FORMAT (with metadata)
# ============================================================================

EXAMPLE_FULL_OUTPUT = {
    "image_id": "img_0123",
    "objects": EXAMPLE_OUTPUT["objects"],
    "metadata": {
        "image_width": 1920,
        "image_height": 1080,
        "inference_time_ms": 45.3,
        "model_name": "segmentation_yolov8-seg_m_tree_building_fence",
        "timestamp": "2026-01-30T10:30:00.000Z",
        "num_objects": 4
    }
}

# ============================================================================
# GEOJSON OUTPUT FORMAT
# ============================================================================

EXAMPLE_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "id": "tree_001",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [245.5, 312.0],
                        [258.3, 298.7],
                        [275.1, 305.2],
                        [282.0, 325.8],
                        [270.4, 342.1],
                        [251.6, 339.5],
                        [245.5, 312.0]
                    ]
                ]
            },
            "properties": {
                "object_id": "tree_001",
                "type": "tree",
                "confidence": 0.88,
                "area_pixels": 2450,
                "bbox": [245.5, 298.7, 36.5, 43.4]
            }
        },
        {
            "type": "Feature",
            "id": "building_001",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [100.0, 400.0],
                        [200.0, 400.0],
                        [200.0, 500.0],
                        [100.0, 500.0],
                        [100.0, 400.0]
                    ]
                ]
            },
            "properties": {
                "object_id": "building_001",
                "type": "building",
                "confidence": 0.95,
                "area_pixels": 10000,
                "bbox": [100.0, 400.0, 100.0, 100.0]
            }
        }
    ],
    "properties": {
        "image_id": "img_0123",
        "timestamp": "2026-01-30T10:30:00.000Z"
    }
}


# ============================================================================
# MODEL BEHAVIOR SUMMARY
# ============================================================================

MODEL_BEHAVIOR_SUMMARY = """
SEGMENTATION MODEL BEHAVIOR SUMMARY
===================================

1. INPUT
   - Aerial/satellite images (RGB)
   - Supported formats: JPG, PNG, TIFF
   - Recommended resolution: 640x640 or higher

2. OUTPUT
   - JSON with detected objects
   - Each object contains:
     - object_id: Unique identifier (e.g., "tree_001")
     - type: Object class ("tree", "building", "fence")
     - confidence: Detection confidence (0.0 to 1.0)
     - geometry: GeoJSON Polygon with coordinates

3. WHAT THE MODEL DETECTS
   ✓ Tree crowns/canopy (top-down view)
   ✓ Building rooftops
   ✓ Fences (if trained on fence data)

4. WHAT THE MODEL DOES NOT DETECT
   ✗ Tree trunks (handled separately by spatial module)
   ✗ Building foundations
   ✗ Pipeline proximity
   ✗ Collision/intersection logic
   ✗ Risk levels

5. DOWNSTREAM USAGE
   - Output is designed to work with:
     - Real pipeline workflows
     - Pseudo pipeline testing
     - Shavari's intersection calculation module
   
   - Intersection module uses polygon geometry to:
     - Calculate tree trunk positions (from canopy centroid)
     - Determine intersection with pipeline routes
     - Assess clearance requirements

6. CONFIDENCE THRESHOLDS
   - Default: 0.35
   - Recommended for production: 0.5+
   - Low threshold finds more objects but more false positives

7. CLASSES
   - tree (class_id: 0)
   - building (class_id: 1)
   - fence (class_id: 2, if available)
"""


def print_example_output():
    """Print example output in required format."""
    print("REQUIRED OUTPUT FORMAT:")
    print("=" * 60)
    print(json.dumps(EXAMPLE_OUTPUT, indent=2))


def print_model_summary():
    """Print model behavior summary."""
    print(MODEL_BEHAVIOR_SUMMARY)


if __name__ == "__main__":
    print_example_output()
    print("\n")
    print_model_summary()
