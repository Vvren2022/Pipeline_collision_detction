# -*- coding: utf-8 -*-
"""
Data Module

Dataset management, preprocessing, and augmentation for detection pipeline.

Usage:
    from app.data import DatasetManager, setup_dataset
    
    # Download and process a dataset
    manager = DatasetManager()
    manager.download("aerial-cactus")
    manager.process_dataset("aerial-cactus", apply_preprocessing=True)
    
    # Or one-liner
    data_path = setup_dataset("aerial-cactus")
"""

from .dataset_manager import DatasetManager, ImageProcessor, setup_dataset
from .augmentation import AugmentationPipeline, GroundingPreprocessor, MaskGenerator

__all__ = [
    # Dataset management
    "DatasetManager",
    "ImageProcessor",
    "setup_dataset",
    
    # Augmentation
    "AugmentationPipeline",
    "GroundingPreprocessor",
    "MaskGenerator",
]
