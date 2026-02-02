# -*- coding: utf-8 -*-
"""
Detection Output Formatter

Formats segmentation model outputs into the REQUIRED format for
downstream pipeline processing and intersection calculations.

REQUIRED OUTPUT FORMAT (as per task specification):
{
  "image_id": "img_0123",
  "objects": [
    {
      "object_id": "tree_001",
      "type": "tree",
      "confidence": 0.88,
      "geometry": {
        "type": "Polygon",
        "coordinates": [...]
      }
    }
  ]
}

This format is compatible with:
- Real pipeline workflows
- Pseudo pipeline testing
- Shavari's intersection calculation module

Author: Viren
Date: January 2026
"""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
import cv2
from datetime import datetime


@dataclass
class DetectedObject:
    """
    Single detected object with segmentation mask.
    
    Contains ONLY appearance-based information:
    - Object type (tree, building, fence)
    - Confidence score
    - Segmentation geometry (polygon)
    
    Does NOT contain:
    - Trunk positions
    - Pipeline proximity
    - Risk levels
    - Collision information
    """
    
    object_id: str
    object_type: str  # "tree", "building", "fence"
    confidence: float
    
    # Geometry as polygon coordinates [[x1,y1], [x2,y2], ...]
    polygon_coords: List[List[float]] = field(default_factory=list)
    
    # Optional: bounding box for quick filtering [x, y, width, height]
    bbox: Optional[List[float]] = None
    
    # Optional: area in pixels
    area_pixels: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to the REQUIRED output format.
        
        Returns the exact format specified in task requirements.
        """
        return {
            "object_id": self.object_id,
            "type": self.object_type,
            "confidence": round(self.confidence, 4),
            "geometry": {
                "type": "Polygon",
                "coordinates": [self.polygon_coords]  # GeoJSON format
            }
        }
    
    def to_geojson_feature(self) -> Dict[str, Any]:
        """Convert to GeoJSON Feature format."""
        return {
            "type": "Feature",
            "id": self.object_id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [self.polygon_coords]
            },
            "properties": {
                "object_id": self.object_id,
                "type": self.object_type,
                "confidence": round(self.confidence, 4),
                "area_pixels": self.area_pixels,
                "bbox": self.bbox,
            }
        }


@dataclass 
class DetectionOutput:
    """
    Complete detection output for an image.
    
    This is the FINAL OUTPUT FORMAT that goes to downstream modules.
    """
    
    image_id: str
    objects: List[DetectedObject] = field(default_factory=list)
    
    # Metadata (not required but useful)
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    inference_time_ms: Optional[float] = None
    model_name: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to the REQUIRED output format.
        
        This is the exact format specified in the task requirements:
        {
          "image_id": "img_0123",
          "objects": [...]
        }
        """
        return {
            "image_id": self.image_id,
            "objects": [obj.to_dict() for obj in self.objects]
        }
    
    def to_full_dict(self) -> Dict[str, Any]:
        """Convert to full format including metadata."""
        result = self.to_dict()
        result["metadata"] = {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "inference_time_ms": self.inference_time_ms,
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "num_objects": len(self.objects),
        }
        return result
    
    def to_geojson(self) -> Dict[str, Any]:
        """Convert to GeoJSON FeatureCollection."""
        return {
            "type": "FeatureCollection",
            "features": [obj.to_geojson_feature() for obj in self.objects],
            "properties": {
                "image_id": self.image_id,
                "timestamp": self.timestamp,
            }
        }
    
    def save_json(self, filepath: Union[str, Path]) -> None:
        """Save to JSON file (required format)."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def save_full_json(self, filepath: Union[str, Path]) -> None:
        """Save to JSON file with metadata."""
        with open(filepath, 'w') as f:
            json.dump(self.to_full_dict(), f, indent=2)
    
    def save_geojson(self, filepath: Union[str, Path]) -> None:
        """Save as GeoJSON."""
        with open(filepath, 'w') as f:
            json.dump(self.to_geojson(), f, indent=2)
    
    def filter_by_confidence(self, min_confidence: float) -> "DetectionOutput":
        """Return new output with only objects above confidence threshold."""
        filtered = [obj for obj in self.objects if obj.confidence >= min_confidence]
        return DetectionOutput(
            image_id=self.image_id,
            objects=filtered,
            image_width=self.image_width,
            image_height=self.image_height,
            model_name=self.model_name,
        )
    
    def filter_by_type(self, object_types: List[str]) -> "DetectionOutput":
        """Return new output with only specified object types."""
        filtered = [obj for obj in self.objects if obj.object_type in object_types]
        return DetectionOutput(
            image_id=self.image_id,
            objects=filtered,
            image_width=self.image_width,
            image_height=self.image_height,
            model_name=self.model_name,
        )
    
    def get_objects_by_type(self, object_type: str) -> List[DetectedObject]:
        """Get all objects of a specific type."""
        return [obj for obj in self.objects if obj.object_type == object_type]
    
    @property
    def trees(self) -> List[DetectedObject]:
        """Get all tree detections."""
        return self.get_objects_by_type("tree")
    
    @property
    def buildings(self) -> List[DetectedObject]:
        """Get all building detections."""
        return self.get_objects_by_type("building")
    
    @property
    def fences(self) -> List[DetectedObject]:
        """Get all fence detections."""
        return self.get_objects_by_type("fence")


# ============================================================================
# CONVERSION FUNCTIONS
# ============================================================================

def mask_to_polygon(
    mask: np.ndarray,
    simplify_tolerance: float = 2.0,
    min_area: int = 100
) -> List[List[float]]:
    """
    Convert binary mask to polygon coordinates.
    
    Args:
        mask: Binary mask (H, W) with 0/1 or 0/255 values
        simplify_tolerance: Douglas-Peucker simplification tolerance
        min_area: Minimum contour area to consider
        
    Returns:
        List of [x, y] coordinates forming the polygon
    """
    # Ensure uint8
    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    
    # Find contours
    contours, _ = cv2.findContours(
        mask_uint8, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    if not contours:
        return []
    
    # Get largest contour above min_area
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid_contours:
        return []
    
    largest_contour = max(valid_contours, key=cv2.contourArea)
    
    # Simplify polygon
    if simplify_tolerance > 0:
        epsilon = simplify_tolerance * cv2.arcLength(largest_contour, True) / 100
        largest_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # Convert to list of [x, y]
    points = largest_contour.squeeze().tolist()
    
    # Ensure it's a list of lists (not just flat if only 1 point)
    if isinstance(points[0], (int, float)):
        points = [points]
    
    # Close polygon if not already closed
    if points and points[0] != points[-1]:
        points.append(points[0])
    
    return points


def format_detection_output(
    masks: List[np.ndarray],
    labels: List[str],
    confidences: List[float],
    image_id: str,
    image_shape: Optional[tuple] = None,
    simplify_tolerance: float = 2.0,
    min_area: int = 100,
    model_name: str = "segmentation_model",
    inference_time_ms: float = 0.0,
) -> DetectionOutput:
    """
    Format raw detection results into the REQUIRED output format.
    
    This is the MAIN function to convert model output to deliverable format.
    
    Args:
        masks: List of binary masks from model
        labels: List of class labels ("tree", "building", "fence")
        confidences: List of confidence scores
        image_id: Unique identifier for the image
        image_shape: Optional (H, W) tuple
        simplify_tolerance: Polygon simplification tolerance
        min_area: Minimum mask area in pixels
        model_name: Name of the model used
        inference_time_ms: Inference time in milliseconds
        
    Returns:
        DetectionOutput in the REQUIRED format
        
    Example:
        >>> output = format_detection_output(
        ...     masks=[mask1, mask2],
        ...     labels=["tree", "building"],
        ...     confidences=[0.88, 0.92],
        ...     image_id="img_0123"
        ... )
        >>> output.save_json("detection.json")
    """
    objects = []
    
    for i, (mask, label, conf) in enumerate(zip(masks, labels, confidences)):
        # Convert mask to polygon
        polygon = mask_to_polygon(mask, simplify_tolerance, min_area)
        
        if not polygon:
            continue
        
        # Calculate bounding box
        mask_points = np.array(polygon)
        x_min, y_min = mask_points.min(axis=0)
        x_max, y_max = mask_points.max(axis=0)
        bbox = [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]
        
        # Calculate area
        area = int(np.sum(mask > 0))
        
        # Generate object ID
        type_count = sum(1 for obj in objects if obj.object_type == label)
        object_id = f"{label}_{type_count + 1:03d}"
        
        objects.append(DetectedObject(
            object_id=object_id,
            object_type=label,
            confidence=float(conf),
            polygon_coords=polygon,
            bbox=bbox,
            area_pixels=area,
        ))
    
    return DetectionOutput(
        image_id=image_id,
        objects=objects,
        image_width=image_shape[1] if image_shape else None,
        image_height=image_shape[0] if image_shape else None,
        inference_time_ms=inference_time_ms,
        model_name=model_name,
    )


def load_detection_output(filepath: Union[str, Path]) -> DetectionOutput:
    """Load DetectionOutput from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    objects = []
    for obj_data in data.get("objects", []):
        coords = obj_data["geometry"]["coordinates"][0] if obj_data.get("geometry") else []
        objects.append(DetectedObject(
            object_id=obj_data["object_id"],
            object_type=obj_data["type"],
            confidence=obj_data["confidence"],
            polygon_coords=coords,
        ))
    
    return DetectionOutput(
        image_id=data["image_id"],
        objects=objects,
    )
