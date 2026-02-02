# -*- coding: utf-8 -*-
"""
Segmentation Model Trainer

Fine-tunes a pretrained segmentation model on the dataset provided by Romina.

Training Focus:
- Stable masks
- Clean boundaries
- Generalization to different images

Model learns ONLY object appearance:
- Trees (crowns/canopy)
- Buildings (rooftops)
- Fences

Model does NOT learn:
- Tree trunks
- Building foundations
- Pipeline proximity
- Collision/intersection logic

Author: Viren
Date: January 2026
Coordination: Dataset from Romina (starting Monday)
"""

import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import json

from .model_config import (
    SegmentationModelConfig,
    ModelArchitecture,
    SUPPORTED_CLASSES,
)

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """
    Configuration for Romina's dataset.
    
    Coordinate with Romina to confirm:
    - Annotation format (COCO, YOLO, etc.)
    - Train/validation split
    - Class labels alignment
    """
    
    # Dataset paths (to be updated when dataset is received)
    dataset_root: str = "./data/romina_dataset"
    train_images: str = "images/train"
    val_images: str = "images/val"
    train_labels: str = "labels/train"
    val_labels: str = "labels/val"
    
    # Annotation format
    annotation_format: str = "yolo"  # Options: "yolo", "coco", "pascal_voc"
    
    # Class mapping (coordinate with Romina)
    class_names: List[str] = field(default_factory=lambda: ["tree", "building", "fence"])
    
    # Split ratio (if we need to split)
    train_ratio: float = 0.8
    val_ratio: float = 0.2
    
    def get_data_yaml(self) -> Dict[str, Any]:
        """Generate YOLO data.yaml format."""
        return {
            "path": self.dataset_root,
            "train": self.train_images,
            "val": self.val_images,
            "names": {i: name for i, name in enumerate(self.class_names)},
            "nc": len(self.class_names),
        }
    
    def save_data_yaml(self, filepath: str) -> None:
        """Save data.yaml for YOLO training."""
        import yaml
        
        data = self.get_data_yaml()
        with open(filepath, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        
        logger.info(f"Saved data.yaml to: {filepath}")


@dataclass
class TrainingMetrics:
    """Track training metrics."""
    epoch: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    mask_loss: float = 0.0
    box_loss: float = 0.0
    cls_loss: float = 0.0
    mAP50: float = 0.0
    mAP50_95: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "mask_loss": self.mask_loss,
            "box_loss": self.box_loss,
            "cls_loss": self.cls_loss,
            "mAP50": self.mAP50,
            "mAP50_95": self.mAP50_95,
        }


class SegmentationTrainer:
    """
    Trainer for segmentation model.
    
    Training Guidelines (from task):
    1. Use pretrained segmentation model
    2. Fine-tune on Romina's dataset
    3. Focus on:
       - Stable masks
       - Clean boundaries
       - Generalization
    
    Usage:
        trainer = SegmentationTrainer(
            model_config=SegmentationModelConfig(),
            dataset_config=DatasetConfig()
        )
        trainer.train()
        trainer.export_model("./models/best.pt")
    """
    
    def __init__(
        self,
        model_config: Optional[SegmentationModelConfig] = None,
        dataset_config: Optional[DatasetConfig] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model_config: Model configuration
            dataset_config: Dataset configuration (from Romina)
        """
        self.model_config = model_config or SegmentationModelConfig()
        self.dataset_config = dataset_config or DatasetConfig()
        
        self._model = None
        self._results = None
        self._metrics_history: List[TrainingMetrics] = []
    
    def prepare_dataset(self) -> str:
        """
        Prepare dataset for training.
        
        Coordination with Romina:
        - Validate annotation format
        - Confirm train/validation split
        - Align class labels
        
        Returns:
            Path to data.yaml file
        """
        logger.info("Preparing dataset...")
        
        dataset_root = Path(self.dataset_config.dataset_root)
        
        # Check if dataset exists
        if not dataset_root.exists():
            logger.warning(
                f"Dataset not found at {dataset_root}. "
                "Waiting for Romina's dataset (starting Monday)."
            )
            # Create placeholder structure
            dataset_root.mkdir(parents=True, exist_ok=True)
            (dataset_root / "images" / "train").mkdir(parents=True, exist_ok=True)
            (dataset_root / "images" / "val").mkdir(parents=True, exist_ok=True)
            (dataset_root / "labels" / "train").mkdir(parents=True, exist_ok=True)
            (dataset_root / "labels" / "val").mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Created placeholder structure at {dataset_root}")
        
        # Generate and save data.yaml
        data_yaml_path = dataset_root / "data.yaml"
        self.dataset_config.save_data_yaml(str(data_yaml_path))
        
        return str(data_yaml_path)
    
    def train(
        self,
        resume: bool = False,
        resume_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Train the segmentation model.
        
        Training focus (from task):
        - Stable masks
        - Clean boundaries
        - Generalization
        
        Args:
            resume: Resume from previous training
            resume_path: Path to checkpoint to resume from
            
        Returns:
            Training results dictionary
        """
        logger.info("=" * 60)
        logger.info("STARTING SEGMENTATION MODEL TRAINING")
        logger.info("=" * 60)
        logger.info(f"Architecture: {self.model_config.architecture.value}")
        logger.info(f"Model size: {self.model_config.model_size.value}")
        logger.info(f"Classes: {self.model_config.classes}")
        logger.info(f"Epochs: {self.model_config.epochs}")
        logger.info("=" * 60)
        
        # Prepare dataset
        data_yaml_path = self.prepare_dataset()
        
        if self.model_config.architecture == ModelArchitecture.YOLOV8_SEG:
            return self._train_yolo(data_yaml_path, resume, resume_path)
        else:
            raise NotImplementedError(
                f"Training for {self.model_config.architecture} not yet implemented"
            )
    
    def _train_yolo(
        self,
        data_yaml_path: str,
        resume: bool,
        resume_path: Optional[str],
    ) -> Dict[str, Any]:
        """Train YOLOv8 segmentation model."""
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("ultralytics not installed. Install with: pip install ultralytics")
            raise
        
        # Load pretrained model
        if resume and resume_path:
            logger.info(f"Resuming from: {resume_path}")
            self._model = YOLO(resume_path)
        else:
            model_path = self.model_config.get_yolo_model_path()
            logger.info(f"Loading pretrained model: {model_path}")
            self._model = YOLO(model_path)
        
        # Training arguments focused on mask quality
        train_args = {
            "data": data_yaml_path,
            "epochs": self.model_config.epochs,
            "batch": self.model_config.batch_size,
            "imgsz": self.model_config.image_size,
            "lr0": self.model_config.learning_rate,
            "weight_decay": self.model_config.weight_decay,
            
            # Augmentation for generalization
            "augment": self.model_config.augmentation_enabled,
            "mosaic": self.model_config.mosaic_prob,
            "mixup": self.model_config.mixup_prob,
            "hsv_h": self.model_config.hsv_h,
            "hsv_s": self.model_config.hsv_s,
            "hsv_v": self.model_config.hsv_v,
            
            # Loss weights for stable masks and clean boundaries
            "box": self.model_config.box_ratio,
            "cls": self.model_config.cls_ratio,
            
            # Regularization
            "dropout": self.model_config.dropout,
            "label_smoothing": self.model_config.label_smoothing,
            
            # Output
            "project": self.model_config.model_save_dir,
            "name": self.model_config.get_model_name(),
            "exist_ok": True,
            "verbose": True,
            "plots": True,
            "save": True,
        }
        
        logger.info("Starting YOLOv8-seg training...")
        logger.info(f"Training args: {train_args}")
        
        # Run training
        self._results = self._model.train(**train_args)
        
        # Log final metrics
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        
        return self._get_training_summary()
    
    def _get_training_summary(self) -> Dict[str, Any]:
        """Get training summary."""
        if self._results is None:
            return {}
        
        return {
            "model_name": self.model_config.get_model_name(),
            "architecture": self.model_config.architecture.value,
            "classes": self.model_config.classes,
            "epochs": self.model_config.epochs,
            "best_model_path": str(Path(self._results.save_dir) / "weights" / "best.pt"),
            "last_model_path": str(Path(self._results.save_dir) / "weights" / "last.pt"),
        }
    
    def export_model(
        self,
        output_path: str,
        format: str = "pt",
    ) -> str:
        """
        Export trained model.
        
        Args:
            output_path: Path to save exported model
            format: Export format ("pt", "onnx", "torchscript")
            
        Returns:
            Path to exported model
        """
        if self._model is None:
            raise RuntimeError("No model trained yet. Call train() first.")
        
        if format == "pt":
            # Copy best weights
            import shutil
            best_path = Path(self._results.save_dir) / "weights" / "best.pt"
            shutil.copy(best_path, output_path)
            logger.info(f"Model exported to: {output_path}")
            return output_path
        else:
            # Use YOLO export for other formats
            export_path = self._model.export(format=format)
            logger.info(f"Model exported to: {export_path}")
            return export_path
    
    def validate(self, data_yaml_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Run validation on the trained model.
        
        Args:
            data_yaml_path: Path to data.yaml (uses training data if not specified)
            
        Returns:
            Validation metrics
        """
        if self._model is None:
            raise RuntimeError("No model trained yet. Call train() first.")
        
        if data_yaml_path is None:
            data_yaml_path = str(Path(self.dataset_config.dataset_root) / "data.yaml")
        
        metrics = self._model.val(data=data_yaml_path)
        
        return {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "mask_mAP50": float(metrics.seg.map50) if hasattr(metrics, 'seg') else None,
            "mask_mAP50_95": float(metrics.seg.map) if hasattr(metrics, 'seg') else None,
        }
    
    def save_training_report(self, output_path: str) -> None:
        """Save training report as JSON."""
        report = {
            "model_config": self.model_config.to_dict(),
            "dataset_config": {
                "root": self.dataset_config.dataset_root,
                "classes": self.dataset_config.class_names,
                "format": self.dataset_config.annotation_format,
            },
            "training_summary": self._get_training_summary(),
            "metrics_history": [m.to_dict() for m in self._metrics_history],
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Training report saved to: {output_path}")


# ============================================================================
# Convenience Functions
# ============================================================================

def train_segmentation_model(
    dataset_root: str,
    output_dir: str = "./models",
    classes: List[str] = ["tree", "building", "fence"],
    epochs: int = 100,
    batch_size: int = 16,
    image_size: int = 640,
) -> Dict[str, Any]:
    """
    Convenience function to train a segmentation model.
    
    Args:
        dataset_root: Path to dataset from Romina
        output_dir: Directory to save trained model
        classes: Classes to detect
        epochs: Number of training epochs
        batch_size: Batch size
        image_size: Input image size
        
    Returns:
        Training results
    
    Example:
        >>> results = train_segmentation_model(
        ...     dataset_root="./data/romina_dataset",
        ...     output_dir="./models",
        ...     epochs=100
        ... )
    """
    model_config = SegmentationModelConfig(
        classes=classes,
        epochs=epochs,
        batch_size=batch_size,
        image_size=image_size,
        model_save_dir=output_dir,
    )
    
    dataset_config = DatasetConfig(
        dataset_root=dataset_root,
        class_names=classes,
    )
    
    trainer = SegmentationTrainer(
        model_config=model_config,
        dataset_config=dataset_config,
    )
    
    return trainer.train()
