# -*- coding: utf-8 -*-
"""
Ground Truth Loader

Load ground truth annotations in various formats for evaluation.
"""

from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
import json
from pathlib import Path
import numpy as np

from ..base import DetectionResult, DetectionMask, BoundingBox

logger = logging.getLogger(__name__)


class AnnotationFormat(Enum):
    """Supported annotation formats."""
    
    COCO = "coco"           # COCO JSON format
    YOLO = "yolo"           # YOLO txt format
    PASCAL_VOC = "voc"      # Pascal VOC XML
    GEOJSON = "geojson"     # GeoJSON polygons
    LABELME = "labelme"     # LabelMe JSON
    MASK_PNG = "mask_png"   # Binary mask images


class GroundTruthLoader:
    """
    Load ground truth annotations for evaluation.
    
    Supports:
    - COCO JSON format
    - YOLO txt format
    - GeoJSON polygons
    - Binary mask images
    - LabelMe JSON
    """
    
    def __init__(self, format: AnnotationFormat = AnnotationFormat.GEOJSON):
        self.format = format
        self._loaders = {
            AnnotationFormat.COCO: self._load_coco,
            AnnotationFormat.YOLO: self._load_yolo,
            AnnotationFormat.GEOJSON: self._load_geojson,
            AnnotationFormat.MASK_PNG: self._load_mask_png,
            AnnotationFormat.LABELME: self._load_labelme,
        }
    
    def load(
        self,
        annotation_path: str,
        image_path: Optional[str] = None,
        image_size: Optional[Tuple[int, int]] = None
    ) -> DetectionResult:
        """
        Load annotations and return as DetectionResult.
        
        Args:
            annotation_path: Path to annotation file
            image_path: Path to corresponding image (for size)
            image_size: (width, height) if known
        
        Returns:
            DetectionResult with loaded annotations
        """
        
        loader = self._loaders.get(self.format)
        if not loader:
            raise ValueError(f"Unsupported format: {self.format}")
        
        return loader(annotation_path, image_path, image_size)
    
    def _load_coco(
        self,
        annotation_path: str,
        image_path: Optional[str],
        image_size: Optional[Tuple[int, int]]
    ) -> DetectionResult:
        """Load COCO format annotations."""
        
        with open(annotation_path, "r") as f:
            data = json.load(f)
        
        # Get image info
        images = {img["id"]: img for img in data.get("images", [])}
        categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
        
        # Find relevant image
        target_image = None
        if image_path:
            image_name = Path(image_path).name
            for img in images.values():
                if img["file_name"] == image_name:
                    target_image = img
                    break
        
        if target_image:
            width = target_image["width"]
            height = target_image["height"]
            target_id = target_image["id"]
        elif image_size:
            width, height = image_size
            target_id = None
        else:
            width, height = 1000, 1000
            target_id = None
        
        masks = []
        boxes = []
        
        for ann in data.get("annotations", []):
            # Filter by image if we have a target
            if target_id is not None and ann.get("image_id") != target_id:
                continue
            
            label = categories.get(ann.get("category_id"), "unknown")
            
            # Get bounding box
            if "bbox" in ann:
                x, y, w, h = ann["bbox"]
                boxes.append(BoundingBox(
                    x=int(x),
                    y=int(y),
                    width=int(w),
                    height=int(h),
                    confidence=1.0,
                    label=label
                ))
            
            # Get segmentation mask
            if "segmentation" in ann:
                mask = self._polygon_to_mask(
                    ann["segmentation"],
                    width, height
                )
                masks.append(DetectionMask(
                    mask=mask,
                    confidence=1.0,
                    label=label,
                    area_pixels=int(np.sum(mask > 0))
                ))
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            strategy_name="ground_truth",
            prompts_used=[],
            image_width=width,
            image_height=height,
            image_path=image_path
        )
    
    def _load_yolo(
        self,
        annotation_path: str,
        image_path: Optional[str],
        image_size: Optional[Tuple[int, int]]
    ) -> DetectionResult:
        """Load YOLO format annotations (class x_center y_center width height)."""
        
        # Get image size
        if image_size:
            width, height = image_size
        elif image_path:
            # Try to get from image
            try:
                import cv2
                img = cv2.imread(image_path)
                height, width = img.shape[:2]
            except:
                width, height = 1000, 1000
        else:
            width, height = 1000, 1000
        
        boxes = []
        
        with open(annotation_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1]) * width
                    y_center = float(parts[2]) * height
                    box_width = float(parts[3]) * width
                    box_height = float(parts[4]) * height
                    
                    x = x_center - box_width / 2
                    y = y_center - box_height / 2
                    
                    boxes.append(BoundingBox(
                        x=int(x),
                        y=int(y),
                        width=int(box_width),
                        height=int(box_height),
                        confidence=1.0,
                        label=str(class_id)
                    ))
        
        return DetectionResult(
            masks=[],
            boxes=boxes,
            strategy_name="ground_truth",
            prompts_used=[],
            image_width=width,
            image_height=height,
            image_path=image_path
        )
    
    def _load_geojson(
        self,
        annotation_path: str,
        image_path: Optional[str],
        image_size: Optional[Tuple[int, int]]
    ) -> DetectionResult:
        """Load GeoJSON format annotations."""
        
        with open(annotation_path, "r") as f:
            data = json.load(f)
        
        features = data.get("features", [])
        
        # Get image size
        if image_size:
            width, height = image_size
        elif image_path:
            try:
                import rasterio
                with rasterio.open(image_path) as src:
                    width = src.width
                    height = src.height
            except:
                width, height = 1000, 1000
        else:
            width, height = 1000, 1000
        
        masks = []
        
        for feature in features:
            geometry = feature.get("geometry", {})
            properties = feature.get("properties", {})
            
            label = properties.get("label", properties.get("class", "unknown"))
            
            if geometry.get("type") == "Polygon":
                coords = geometry.get("coordinates", [[]])[0]
                mask = self._coords_to_mask(coords, width, height)
                
                masks.append(DetectionMask(
                    mask=mask,
                    confidence=1.0,
                    label=label,
                    area_pixels=int(np.sum(mask > 0))
                ))
            
            elif geometry.get("type") == "MultiPolygon":
                for polygon in geometry.get("coordinates", []):
                    coords = polygon[0]
                    mask = self._coords_to_mask(coords, width, height)
                    
                    masks.append(DetectionMask(
                        mask=mask,
                        confidence=1.0,
                        label=label,
                        area_pixels=int(np.sum(mask > 0))
                    ))
        
        return DetectionResult(
            masks=masks,
            boxes=[],
            strategy_name="ground_truth",
            prompts_used=[],
            image_width=width,
            image_height=height,
            image_path=image_path
        )
    
    def _load_mask_png(
        self,
        annotation_path: str,
        image_path: Optional[str],
        image_size: Optional[Tuple[int, int]]
    ) -> DetectionResult:
        """Load binary mask PNG image."""
        
        import cv2
        
        mask_img = cv2.imread(annotation_path, cv2.IMREAD_GRAYSCALE)
        
        if mask_img is None:
            raise ValueError(f"Could not load mask image: {annotation_path}")
        
        height, width = mask_img.shape
        
        # Find connected components as separate masks
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (mask_img > 127).astype(np.uint8),
            connectivity=8
        )
        
        masks = []
        
        for i in range(1, num_labels):  # Skip background
            component_mask = (labels == i).astype(np.uint8)
            area = stats[i, cv2.CC_STAT_AREA]
            
            masks.append(DetectionMask(
                mask=component_mask,
                confidence=1.0,
                label="object",
                area_pixels=area
            ))
        
        return DetectionResult(
            masks=masks,
            boxes=[],
            strategy_name="ground_truth",
            prompts_used=[],
            image_width=width,
            image_height=height,
            image_path=image_path
        )
    
    def _load_labelme(
        self,
        annotation_path: str,
        image_path: Optional[str],
        image_size: Optional[Tuple[int, int]]
    ) -> DetectionResult:
        """Load LabelMe JSON format."""
        
        with open(annotation_path, "r") as f:
            data = json.load(f)
        
        width = data.get("imageWidth", 1000)
        height = data.get("imageHeight", 1000)
        
        if image_size:
            width, height = image_size
        
        masks = []
        
        for shape in data.get("shapes", []):
            label = shape.get("label", "unknown")
            shape_type = shape.get("shape_type", "polygon")
            points = shape.get("points", [])
            
            if shape_type == "polygon" and points:
                mask = self._coords_to_mask(points, width, height)
                
                masks.append(DetectionMask(
                    mask=mask,
                    confidence=1.0,
                    label=label,
                    area_pixels=int(np.sum(mask > 0))
                ))
        
        return DetectionResult(
            masks=masks,
            boxes=[],
            strategy_name="ground_truth",
            prompts_used=[],
            image_width=width,
            image_height=height,
            image_path=image_path
        )
    
    def _polygon_to_mask(
        self,
        segmentation: List,
        width: int,
        height: int
    ) -> np.ndarray:
        """Convert COCO segmentation to binary mask."""
        
        import cv2
        
        mask = np.zeros((height, width), dtype=np.uint8)
        
        for seg in segmentation:
            if isinstance(seg, list) and len(seg) >= 6:
                # Polygon format: [x1, y1, x2, y2, ...]
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)
        
        return mask
    
    def _coords_to_mask(
        self,
        coords: List[List[float]],
        width: int,
        height: int
    ) -> np.ndarray:
        """Convert coordinate list to binary mask."""
        
        import cv2
        
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if coords:
            poly = np.array(coords).astype(np.int32)
            cv2.fillPoly(mask, [poly], 1)
        
        return mask


class GroundTruthGenerator:
    """
    Generate ground truth from high-confidence detections.
    
    Useful for semi-supervised labeling workflows.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.9,
        output_format: AnnotationFormat = AnnotationFormat.GEOJSON
    ):
        self.confidence_threshold = confidence_threshold
        self.output_format = output_format
    
    def generate(
        self,
        detection_result: DetectionResult,
        output_path: str
    ):
        """
        Generate ground truth file from detection result.
        
        Only includes detections above confidence threshold.
        """
        
        # Filter by confidence
        high_conf_masks = [
            m for m in detection_result.masks
            if m.confidence >= self.confidence_threshold
        ]
        
        if self.output_format == AnnotationFormat.GEOJSON:
            self._save_geojson(high_conf_masks, detection_result, output_path)
        elif self.output_format == AnnotationFormat.COCO:
            self._save_coco(high_conf_masks, detection_result, output_path)
        else:
            raise ValueError(f"Output format not supported: {self.output_format}")
    
    def _save_geojson(
        self,
        masks: List[DetectionMask],
        result: DetectionResult,
        output_path: str
    ):
        """Save as GeoJSON."""
        
        import cv2
        
        features = []
        
        for i, mask in enumerate(masks):
            # Convert mask to polygon
            contours, _ = cv2.findContours(
                (mask.mask > 0).astype(np.uint8) * 255,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                coords = contour.reshape(-1, 2).tolist()
                if coords and coords[0] != coords[-1]:
                    coords.append(coords[0])
                
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [coords]
                    },
                    "properties": {
                        "label": mask.label,
                        "confidence": mask.confidence,
                        "id": i
                    }
                })
        
        geojson = {
            "type": "FeatureCollection",
            "features": features
        }
        
        with open(output_path, "w") as f:
            json.dump(geojson, f, indent=2)
    
    def _save_coco(
        self,
        masks: List[DetectionMask],
        result: DetectionResult,
        output_path: str
    ):
        """Save as COCO JSON."""
        
        import cv2
        
        # Build category list
        labels = list(set(m.label for m in masks))
        categories = [
            {"id": i + 1, "name": label}
            for i, label in enumerate(labels)
        ]
        label_to_id = {cat["name"]: cat["id"] for cat in categories}
        
        # Image info
        images = [{
            "id": 1,
            "file_name": Path(result.image_path).name if result.image_path else "image.tif",
            "width": result.image_width,
            "height": result.image_height
        }]
        
        # Annotations
        annotations = []
        
        for i, mask in enumerate(masks):
            # Get bounding box
            contours, _ = cv2.findContours(
                (mask.mask > 0).astype(np.uint8) * 255,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Convert contour to segmentation
                seg = contour.flatten().tolist()
                
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": 1,
                    "category_id": label_to_id.get(mask.label, 1),
                    "bbox": [x, y, w, h],
                    "area": mask.area_pixels,
                    "segmentation": [seg],
                    "iscrowd": 0
                })
        
        coco = {
            "images": images,
            "annotations": annotations,
            "categories": categories
        }
        
        with open(output_path, "w") as f:
            json.dump(coco, f, indent=2)
