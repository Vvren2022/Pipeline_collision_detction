# -*- coding: utf-8 -*-
"""
Segmentation Model Configuration

Defines configuration for the segmentation model including:
- Supported classes (tree, building, fence)
- Model architecture settings
- Training hyperparameters
- Inference settings

Author: Viren
Date: January 2026
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
from pathlib import Path


# ============================================================================
# SUPPORTED CLASSES - Coordinated with Romina's dataset
# ============================================================================

SUPPORTED_CLASSES = {
    "tree": 0,
    "building": 1,
    "fence": 2,  # If available in dataset
}

CLASS_NAMES = {v: k for k, v in SUPPORTED_CLASSES.items()}


class ModelArchitecture(Enum):
    """Supported segmentation architectures."""
    YOLOV8_SEG = "yolov8-seg"       # Fast, good for production
    MASK_RCNN = "mask-rcnn"          # Accurate instance segmentation
    DEEPLABV3 = "deeplabv3"          # Strong semantic segmentation
    SAM = "sam"                       # Segment Anything - zero-shot


class ModelSize(Enum):
    """Model size variants."""
    NANO = "n"      # Fastest, smallest
    SMALL = "s"     # Good balance
    MEDIUM = "m"    # Better accuracy
    LARGE = "l"     # High accuracy
    XLARGE = "x"    # Highest accuracy


@dataclass
class SegmentationModelConfig:
    """
    Configuration for segmentation model training and inference.
    
    This config focuses ONLY on object appearance detection.
    No pipeline-related or collision-related parameters here.
    
    Usage:
        config = SegmentationModelConfig(
            architecture=ModelArchitecture.YOLOV8_SEG,
            model_size=ModelSize.MEDIUM,
            classes=["tree", "building"]
        )
    """
    
    # ========================================================================
    # Architecture Settings
    # ========================================================================
    
    architecture: ModelArchitecture = ModelArchitecture.YOLOV8_SEG
    model_size: ModelSize = ModelSize.MEDIUM
    
    # Pre-trained weights (for fine-tuning)
    pretrained_weights: Optional[str] = None
    
    # ========================================================================
    # Classes to Detect
    # ========================================================================
    
    classes: List[str] = field(default_factory=lambda: ["tree", "building"])
    
    # ========================================================================
    # Training Hyperparameters
    # ========================================================================
    
    # Basic training
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0005
    
    # Image size (input resolution)
    image_size: int = 640
    
    # Augmentation
    augmentation_enabled: bool = True
    mosaic_prob: float = 1.0
    mixup_prob: float = 0.1
    hsv_h: float = 0.015  # HSV hue augmentation
    hsv_s: float = 0.7    # HSV saturation augmentation
    hsv_v: float = 0.4    # HSV value augmentation
    
    # Regularization
    dropout: float = 0.0
    label_smoothing: float = 0.0
    
    # ========================================================================
    # Inference Settings
    # ========================================================================
    
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    max_detections: int = 300
    
    # Mask quality settings
    mask_simplify_tolerance: float = 2.0  # Polygon simplification
    min_mask_area: int = 100              # Minimum mask area in pixels
    
    # ========================================================================
    # Training Focus Settings
    # Note: These emphasize APPEARANCE learning, not spatial relationships
    # ========================================================================
    
    # Focus on clean boundaries and stable masks
    mask_ratio: float = 4.0               # Mask loss weight
    box_ratio: float = 7.5                # Box loss weight
    cls_ratio: float = 0.5                # Classification loss weight
    
    # ========================================================================
    # Paths
    # ========================================================================
    
    model_save_dir: str = "./models"
    output_dir: str = "./outputs"
    
    def get_model_name(self) -> str:
        """Generate model filename."""
        classes_str = "_".join(self.classes)
        return f"segmentation_{self.architecture.value}_{self.model_size.value}_{classes_str}"
    
    def get_yolo_model_path(self) -> str:
        """Get YOLO pre-trained model path."""
        if self.architecture == ModelArchitecture.YOLOV8_SEG:
            return f"yolov8{self.model_size.value}-seg.pt"
        return ""
    
    def validate(self) -> bool:
        """Validate configuration."""
        # Check classes are supported
        for cls in self.classes:
            if cls not in SUPPORTED_CLASSES:
                raise ValueError(f"Unknown class: {cls}. Supported: {list(SUPPORTED_CLASSES.keys())}")
        
        # Check confidence threshold
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        
        # Check image size
        if self.image_size < 320:
            raise ValueError("image_size should be at least 320")
        
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "architecture": self.architecture.value,
            "model_size": self.model_size.value,
            "pretrained_weights": self.pretrained_weights,
            "classes": self.classes,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "image_size": self.image_size,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
        }


# ============================================================================
# Default Configurations
# ============================================================================

def get_training_config() -> SegmentationModelConfig:
    """Get default training configuration."""
    return SegmentationModelConfig(
        architecture=ModelArchitecture.YOLOV8_SEG,
        model_size=ModelSize.MEDIUM,
        classes=["tree", "building", "fence"],
        epochs=100,
        batch_size=16,
        image_size=640,
        confidence_threshold=0.35,
        augmentation_enabled=True,
    )


def get_inference_config() -> SegmentationModelConfig:
    """Get default inference configuration."""
    return SegmentationModelConfig(
        architecture=ModelArchitecture.YOLOV8_SEG,
        model_size=ModelSize.MEDIUM,
        classes=["tree", "building", "fence"],
        confidence_threshold=0.35,
        iou_threshold=0.5,
        max_detections=300,
    )
