# -*- coding: utf-8 -*-
"""
Sample Dataset Downloader

Downloads sample aerial/satellite imagery datasets for testing
the detection pipeline.

Options:
1. Kaggle datasets (recommended - requires API key)
2. Synthetic data generation (always works)
3. Roboflow public datasets
"""

import os
import urllib.request
import zipfile
import tarfile
import json
import subprocess
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Downloads sample datasets for testing."""
    
    # Kaggle datasets (require kaggle API)
    KAGGLE_DATASETS = {
        "aerial-cactus": {
            "id": "irvingvasquez/cactus-aerial-photos",
            "description": "Aerial photos of cactus from drone imagery (small, good for testing)",
            "size_mb": 100,
        },
        "semantic-drone": {
            "id": "bulentsiyah/semantic-drone-dataset",
            "description": "Semantic segmentation dataset from drone",
            "size_mb": 500,
        },
        "aerial-imagery": {
            "id": "humansintheloop/semantic-segmentation-of-aerial-imagery",
            "description": "Dubai aerial imagery with semantic labels",
            "size_mb": 200,
        },
        "forest-aerial": {
            "id": "quadeer15sh/augmented-forest-segmentation",
            "description": "Forest aerial imagery for segmentation",
            "size_mb": 150,
        },
    }
    
    def __init__(self, data_dir: str = "data/samples"):
        """
        Initialize downloader.
        
        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_sample_images(self) -> List[Path]:
        """
        Generate sample images since external downloads are unreliable.
        
        Returns:
            List of created file paths
        """
        logger.info("Creating sample test images (external downloads unreliable)...")
        return self.create_realistic_test_data(num_images=10)
    
    def download_from_kaggle(
        self, 
        dataset_key: str,
    ) -> Optional[Path]:
        """
        Download dataset from Kaggle.
        
        Requires: pip install kaggle
        And: ~/.kaggle/kaggle.json with your API key
        
        Get API key from: https://www.kaggle.com/settings -> API -> Create New Token
        
        Args:
            dataset_key: Key from KAGGLE_DATASETS dict
            
        Returns:
            Path to downloaded dataset
        """
        if dataset_key not in self.KAGGLE_DATASETS:
            logger.error(f"Unknown dataset: {dataset_key}")
            logger.info(f"Available: {list(self.KAGGLE_DATASETS.keys())}")
            return None
        
        dataset_info = self.KAGGLE_DATASETS[dataset_key]
        dataset_id = dataset_info["id"]
        
        try:
            # Try using kaggle CLI
            output_dir = self.data_dir / dataset_key
            output_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Downloading from Kaggle: {dataset_id}")
            logger.info(f"Size: ~{dataset_info['size_mb']} MB")
            
            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", dataset_id, "-p", str(output_dir), "--unzip"],
                capture_output=True,
                text=True,
            )
            
            if result.returncode == 0:
                logger.info(f"Downloaded to: {output_dir}")
                return output_dir
            else:
                logger.error(f"Kaggle CLI error: {result.stderr}")
                
        except FileNotFoundError:
            logger.error("Kaggle CLI not found. Install with: pip install kaggle")
            logger.info("Then create API key at: https://www.kaggle.com/settings -> API")
            logger.info("Save kaggle.json to: ~/.kaggle/kaggle.json (Linux/Mac) or C:\\Users\\<user>\\.kaggle\\kaggle.json (Windows)")
        except Exception as e:
            logger.error(f"Kaggle download failed: {e}")
        
        return None
    
    def download_inria_sample(self) -> Optional[Path]:
        """
        Download Inria Aerial Image Labeling sample.
        
        Source: https://project.inria.fr/aerialimagelabeling/
        """
        # Inria provides a small sample for testing
        url = "https://files.inria.fr/aerialimagelabeling/aerialimagelabeling.7z.001"
        
        logger.warning("Inria dataset is large (15GB+). Consider using Kaggle subset.")
        logger.info("For testing, use download_sample_images() instead.")
        return None
    
    def create_synthetic_test_data(self, num_images: int = 5) -> List[Path]:
        """
        Create synthetic test images for unit testing.
        
        Creates simple images with known shapes for testing
        detection pipeline without real data.
        
        Args:
            num_images: Number of synthetic images to create
            
        Returns:
            List of created file paths
        """
        return self.create_realistic_test_data(num_images)
    
    def create_realistic_test_data(
        self, 
        num_images: int = 10,
        image_size: int = 512
    ) -> List[Path]:
        """
        Create realistic-looking aerial test images.
        
        Generates images that mimic real aerial photography:
        - Varied terrain (grass, roads, paths)
        - Tree canopies with shadows
        - Building structures
        - Power line corridors
        
        Args:
            num_images: Number of images to create
            image_size: Size of images (square)
            
        Returns:
            List of created file paths
        """
        try:
            import numpy as np
            import cv2
        except ImportError:
            logger.error("OpenCV required: pip install opencv-python")
            return []
        
        created = []
        synthetic_dir = self.data_dir / "synthetic"
        synthetic_dir.mkdir(exist_ok=True)
        
        # Also create ground truth labels
        labels_dir = self.data_dir / "labels"
        labels_dir.mkdir(exist_ok=True)
        
        for i in range(num_images):
            np.random.seed(i * 42)  # Reproducible
            
            img = np.zeros((image_size, image_size, 3), dtype=np.uint8)
            labels = []
            
            # 1. Create terrain background
            self._add_terrain(img, image_size)
            
            # 2. Add road/corridor
            road_info = self._add_road(img, image_size)
            
            # 3. Add trees with shadows
            tree_labels = self._add_trees(img, image_size, num_trees=np.random.randint(8, 20))
            labels.extend(tree_labels)
            
            # 4. Add buildings
            building_labels = self._add_buildings(img, image_size, num_buildings=np.random.randint(0, 4))
            labels.extend(building_labels)
            
            # 5. Add noise/texture
            noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # 6. Apply slight blur (realistic)
            img = cv2.GaussianBlur(img, (3, 3), 0)
            
            # Save image
            output_path = synthetic_dir / f"aerial_{i:03d}.png"
            cv2.imwrite(str(output_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            created.append(output_path)
            
            # Save labels (YOLO format)
            label_path = labels_dir / f"aerial_{i:03d}.txt"
            with open(label_path, 'w') as f:
                for label in labels:
                    f.write(f"{label['class']} {label['x_center']:.6f} {label['y_center']:.6f} {label['width']:.6f} {label['height']:.6f}\n")
            
        logger.info(f"Created {len(created)} realistic test images with labels")
        return created
    
    def _add_terrain(self, img, size: int):
        """Add grass/ground texture."""
        import numpy as np
        import cv2
        
        # Base green
        base_green = np.array([45, 90, 35])
        
        # Add variation using Perlin-like noise
        for y in range(size):
            for x in range(size):
                variation = np.random.randint(-15, 15)
                color = base_green + variation
                img[y, x] = np.clip(color, 0, 255)
        
        # Add patches of different grass
        for _ in range(np.random.randint(3, 8)):
            cx, cy = np.random.randint(50, size-50, 2)
            radius = np.random.randint(30, 80)
            color = (
                np.random.randint(30, 60),
                np.random.randint(70, 120),
                np.random.randint(25, 50),
            )
            cv2.circle(img, (cx, cy), radius, color, -1)
    
    def _add_road(self, img, size: int) -> dict:
        """Add road/corridor through image."""
        import cv2
        import numpy as np
        
        road_color = (80, 80, 85)
        
        # Random road direction
        if np.random.random() > 0.5:
            # Horizontal road
            y = np.random.randint(size//3, 2*size//3)
            cv2.line(img, (0, y), (size, y), road_color, np.random.randint(20, 40))
        else:
            # Vertical road
            x = np.random.randint(size//3, 2*size//3)
            cv2.line(img, (x, 0), (x, size), road_color, np.random.randint(20, 40))
        
        return {"type": "road"}
    
    def _add_trees(self, img, size: int, num_trees: int) -> List[dict]:
        """Add trees with canopy and shadow."""
        import cv2
        import numpy as np
        
        labels = []
        
        for _ in range(num_trees):
            cx = np.random.randint(30, size-30)
            cy = np.random.randint(30, size-30)
            radius = np.random.randint(12, 35)
            
            # Shadow (offset)
            shadow_offset = radius // 3
            shadow_color = (25, 50, 20)
            cv2.circle(img, (cx + shadow_offset, cy + shadow_offset), 
                      radius, shadow_color, -1)
            
            # Tree canopy (varied green)
            canopy_color = (
                np.random.randint(20, 50),
                np.random.randint(80, 140),
                np.random.randint(20, 50),
            )
            cv2.circle(img, (cx, cy), radius, canopy_color, -1)
            
            # Inner variation
            inner_radius = radius // 2
            inner_color = (
                canopy_color[0] + 10,
                canopy_color[1] + 20,
                canopy_color[2] + 10,
            )
            cv2.circle(img, (cx, cy), inner_radius, inner_color, -1)
            
            # Label (YOLO format: class x_center y_center width height - normalized)
            labels.append({
                "class": 0,  # tree
                "x_center": cx / size,
                "y_center": cy / size,
                "width": (radius * 2) / size,
                "height": (radius * 2) / size,
            })
        
        return labels
    
    def _add_buildings(self, img, size: int, num_buildings: int) -> List[dict]:
        """Add building structures."""
        import cv2
        import numpy as np
        
        labels = []
        
        for _ in range(num_buildings):
            x = np.random.randint(50, size-100)
            y = np.random.randint(50, size-100)
            w = np.random.randint(40, 80)
            h = np.random.randint(40, 80)
            
            # Building color (gray/brown)
            building_color = (
                np.random.randint(100, 160),
                np.random.randint(100, 150),
                np.random.randint(90, 140),
            )
            
            # Shadow
            shadow_offset = 5
            cv2.rectangle(img, (x + shadow_offset, y + shadow_offset), 
                         (x + w + shadow_offset, y + h + shadow_offset), 
                         (50, 50, 50), -1)
            
            # Building
            cv2.rectangle(img, (x, y), (x + w, y + h), building_color, -1)
            
            # Roof detail
            cv2.line(img, (x, y + h//2), (x + w, y + h//2), 
                    (building_color[0]-20, building_color[1]-20, building_color[2]-20), 2)
            
            labels.append({
                "class": 1,  # building
                "x_center": (x + w/2) / size,
                "y_center": (y + h/2) / size,
                "width": w / size,
                "height": h / size,
            })
        
        return labels
    
    def list_available_datasets(self) -> Dict[str, str]:
        """List available datasets with descriptions."""
        datasets = {
            "synthetic": "Generate realistic synthetic aerial images locally (always works)",
        }
        
        for key, info in self.KAGGLE_DATASETS.items():
            datasets[key] = f"Kaggle: {info['description']} (~{info['size_mb']}MB)"
        
        return datasets
    
    def setup_kaggle_instructions(self) -> str:
        """Get instructions for setting up Kaggle API."""
        return """
========================================
KAGGLE SETUP INSTRUCTIONS
========================================

1. Create Kaggle account: https://www.kaggle.com

2. Get API Key:
   - Go to: https://www.kaggle.com/settings
   - Scroll to "API" section
   - Click "Create New Token"
   - Download kaggle.json

3. Install kaggle package:
   pip install kaggle

4. Place kaggle.json:
   - Windows: C:\\Users\\<your-username>\\.kaggle\\kaggle.json
   - Linux/Mac: ~/.kaggle/kaggle.json

5. Download datasets:
   from app.data import DatasetDownloader
   dl = DatasetDownloader()
   dl.download_from_kaggle("aerial-cactus")  # Smallest (~100MB)

Available datasets:
""" + "\n".join([f"  - {k}: {v['description']}" for k, v in self.KAGGLE_DATASETS.items()])


def download_test_data(output_dir: str = "data/samples") -> Dict[str, Any]:
    """
    Convenience function to download test data.
    
    Creates realistic synthetic aerial images with ground truth labels.
    For real datasets, use download_from_kaggle().
    
    Args:
        output_dir: Directory to store data
        
    Returns:
        Dict with paths to created data
    """
    downloader = DatasetDownloader(output_dir)
    
    result = {
        "images": [],
        "labels_dir": None,
    }
    
    # Create realistic synthetic test data
    print("Creating realistic synthetic aerial images...")
    result["images"] = downloader.create_realistic_test_data(num_images=15)
    result["labels_dir"] = Path(output_dir) / "labels"
    
    print(f"\nData saved to: {output_dir}")
    print(f"  - Images: {len(result['images'])} files")
    print(f"  - Labels: {result['labels_dir']}")
    print(f"\nClasses: 0=tree, 1=building")
    print(f"\nFor real datasets, use Kaggle:")
    print(downloader.setup_kaggle_instructions())
    
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_test_data()
