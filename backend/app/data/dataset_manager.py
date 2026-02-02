# -*- coding: utf-8 -*-
"""
Dataset Manager

Downloads real datasets and applies preprocessing/augmentation.
Pipeline: Original Data → Preprocessing → Augmentation → Detection Ready
"""

import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DatasetManager:
    """
    Manages real datasets with preprocessing and augmentation.
    
    Flow:
    1. Download original dataset (Kaggle)
    2. Apply preprocessing (masking, grounding)
    3. Apply augmentation (if needed)
    4. Output detection-ready images
    """
    
    # Recommended Kaggle datasets for aerial/vegetation detection
    DATASETS = {
        "aerial-cactus": {
            "kaggle_id": "irvingvasquez/cactus-aerial-photos",
            "description": "Aerial photos with cactus - good for vegetation detection",
            "size_mb": 100,
            "has_masks": False,
            "image_type": "aerial",
        },
        "semantic-drone": {
            "kaggle_id": "bulentsiyah/semantic-drone-dataset",
            "description": "Drone imagery with semantic segmentation masks",
            "size_mb": 500,
            "has_masks": True,
            "image_type": "drone",
        },
        "forest-segmentation": {
            "kaggle_id": "quadeer15sh/augmented-forest-segmentation",
            "description": "Forest aerial imagery with tree segmentation",
            "size_mb": 150,
            "has_masks": True,
            "image_type": "aerial",
        },
        "aerial-dubai": {
            "kaggle_id": "humansintheloop/semantic-segmentation-of-aerial-imagery",
            "description": "Dubai aerial imagery - buildings, roads, vegetation",
            "size_mb": 200,
            "has_masks": True,
            "image_type": "satellite",
        },
        "massachusetts-roads": {
            "kaggle_id": "balraj98/massachusetts-roads-dataset",
            "description": "Aerial images with road segmentation",
            "size_mb": 300,
            "has_masks": True,
            "image_type": "aerial",
        },
    }
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.augmented_dir = self.data_dir / "augmented"
        
        for d in [self.raw_dir, self.processed_dir, self.augmented_dir]:
            d.mkdir(parents=True, exist_ok=True)
    
    def list_datasets(self) -> Dict[str, str]:
        """List available datasets."""
        return {k: f"{v['description']} (~{v['size_mb']}MB)" 
                for k, v in self.DATASETS.items()}
    
    def download(self, dataset_key: str) -> Optional[Path]:
        """
        Download dataset from Kaggle.
        
        Args:
            dataset_key: Key from DATASETS dict
            
        Returns:
            Path to downloaded dataset or None if failed
        """
        if dataset_key not in self.DATASETS:
            logger.error(f"Unknown dataset: {dataset_key}")
            print(f"Available datasets: {list(self.DATASETS.keys())}")
            return None
        
        info = self.DATASETS[dataset_key]
        kaggle_id = info["kaggle_id"]
        output_dir = self.raw_dir / dataset_key
        
        if output_dir.exists() and any(output_dir.iterdir()):
            logger.info(f"Dataset already exists: {output_dir}")
            return output_dir
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Downloading: {kaggle_id}")
        print(f"Size: ~{info['size_mb']}MB")
        print(f"To: {output_dir}")
        
        try:
            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", kaggle_id, 
                 "-p", str(output_dir), "--unzip"],
                capture_output=True,
                text=True,
            )
            
            if result.returncode == 0:
                print(f"✓ Downloaded successfully")
                return output_dir
            else:
                print(f"✗ Download failed: {result.stderr}")
                self._print_kaggle_setup()
                return None
                
        except FileNotFoundError:
            print("✗ Kaggle CLI not found")
            self._print_kaggle_setup()
            return None
    
    def _print_kaggle_setup(self):
        """Print Kaggle setup instructions."""
        print("""
╔══════════════════════════════════════════════════════════════╗
║                    KAGGLE SETUP REQUIRED                     ║
╠══════════════════════════════════════════════════════════════╣
║ 1. Install: pip install kaggle                               ║
║                                                              ║
║ 2. Get API key from: https://www.kaggle.com/settings         ║
║    → Scroll to "API" → Click "Create New Token"              ║
║    → Downloads kaggle.json                                   ║
║                                                              ║
║ 3. Place kaggle.json:                                        ║
║    Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json             ║
║    Linux:   ~/.kaggle/kaggle.json                            ║
║                                                              ║
║ 4. Run again: manager.download("aerial-cactus")              ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    def process_dataset(
        self,
        dataset_key: str,
        apply_preprocessing: bool = True,
        apply_augmentation: bool = False,
        max_images: int = 500,  # Limit to 500 samples by default
    ) -> Optional[Path]:
        """
        Process downloaded dataset with preprocessing and augmentation.
        
        Args:
            dataset_key: Dataset to process
            apply_preprocessing: Apply image enhancement
            apply_augmentation: Apply data augmentation
            max_images: Maximum number of images to process (default 500)
            
        Returns:
            Path to processed dataset
        """
        raw_path = self.raw_dir / dataset_key
        
        if not raw_path.exists():
            print(f"Dataset not found. Downloading first...")
            raw_path = self.download(dataset_key)
            if raw_path is None:
                return None
        
        # Find images in dataset
        images = self._find_images(raw_path)
        total_found = len(images)
        print(f"Found {total_found} images")
        
        if len(images) == 0:
            print("No images found in dataset")
            return None
        
        # Limit images if specified
        if max_images and len(images) > max_images:
            import random
            random.seed(42)  # Reproducible sampling
            random.shuffle(images)
            images = images[:max_images]
            print(f"Randomly sampled {len(images)} images from {total_found}")
        
        # Process images
        output_dir = self.processed_dir / dataset_key
        output_dir.mkdir(parents=True, exist_ok=True)
        
        processor = ImageProcessor()
        
        for i, img_path in enumerate(images):
            try:
                # Load image
                img = processor.load_image(img_path)
                
                # Apply preprocessing
                if apply_preprocessing:
                    img = processor.preprocess(img)
                
                # Apply augmentation
                if apply_augmentation:
                    augmented = processor.augment(img)
                    for j, aug_img in enumerate(augmented):
                        out_path = output_dir / f"{img_path.stem}_aug{j}.png"
                        processor.save_image(aug_img, out_path)
                else:
                    out_path = output_dir / f"{img_path.stem}.png"
                    processor.save_image(img, out_path)
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{len(images)}")
                    
            except Exception as e:
                logger.warning(f"Failed to process {img_path}: {e}")
        
        print(f"✓ Processed dataset saved to: {output_dir}")
        return output_dir
    
    def _find_images(self, path: Path, extensions: tuple = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')) -> List[Path]:
        """Find all images in directory recursively."""
        images = []
        for ext in extensions:
            images.extend(path.rglob(f"*{ext}"))
            images.extend(path.rglob(f"*{ext.upper()}"))
        return sorted(set(images))


class ImageProcessor:
    """
    Image preprocessing and augmentation for detection.
    
    Preprocessing:
    - CLAHE contrast enhancement
    - Shadow removal
    - Color normalization
    
    Augmentation:
    - Rotation
    - Flip
    - Brightness/contrast variation
    """
    
    def load_image(self, path: Path):
        """Load image from path."""
        import cv2
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not load: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def save_image(self, img, path: Path):
        """Save image to path."""
        import cv2
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    def preprocess(self, img) -> 'np.ndarray':
        """
        Apply preprocessing pipeline for detection.
        
        Steps:
        1. CLAHE for local contrast
        2. Shadow compensation
        3. Color normalization
        """
        import cv2
        import numpy as np
        
        # 1. CLAHE on L channel
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # 2. Shadow compensation (simple)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.equalizeHist(v)
        hsv = cv2.merge([h, s, v])
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # 3. Denoise while preserving edges
        img = cv2.bilateralFilter(img, 5, 50, 50)
        
        return img
    
    def augment(self, img, num_augments: int = 3) -> List['np.ndarray']:
        """
        Generate augmented versions of image.
        
        Returns original + augmented versions.
        """
        import cv2
        import numpy as np
        
        results = [img]  # Original
        
        # Horizontal flip
        results.append(cv2.flip(img, 1))
        
        # Rotation 90
        results.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
        
        # Brightness variation
        bright = cv2.convertScaleAbs(img, alpha=1.2, beta=10)
        results.append(bright)
        
        # Contrast variation  
        contrast = cv2.convertScaleAbs(img, alpha=1.3, beta=0)
        results.append(contrast)
        
        return results[:num_augments + 1]


def setup_dataset(dataset_key: str = "aerial-cactus") -> Optional[Path]:
    """
    One-line function to download and prepare a dataset.
    
    Usage:
        from app.data import setup_dataset
        data_path = setup_dataset("aerial-cactus")
    """
    manager = DatasetManager()
    return manager.process_dataset(
        dataset_key,
        apply_preprocessing=True,
        apply_augmentation=False,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    manager = DatasetManager()
    print("Available datasets:")
    for k, v in manager.list_datasets().items():
        print(f"  - {k}: {v}")
    
    print("\nTo download and process:")
    print("  manager.download('aerial-cactus')")
    print("  manager.process_dataset('aerial-cactus')")
