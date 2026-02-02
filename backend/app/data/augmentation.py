# -*- coding: utf-8 -*-
"""
Image Augmentation Pipeline

Advanced augmentation techniques for aerial imagery:
- Geometric transforms (rotation, flip, scale)
- Color augmentation (brightness, contrast, saturation)
- Weather simulation (haze, shadows)
- Synthetic object insertion
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
import logging

logger = logging.getLogger(__name__)


class AugmentationPipeline:
    """
    Augmentation pipeline for aerial/satellite imagery.
    
    Designed for detection tasks - preserves object locations
    while increasing data variety.
    """
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.transforms: List[Callable] = []
    
    def add_geometric_transforms(self):
        """Add geometric augmentations."""
        self.transforms.extend([
            self._random_flip,
            self._random_rotation,
            self._random_scale,
        ])
        return self
    
    def add_color_transforms(self):
        """Add color augmentations."""
        self.transforms.extend([
            self._random_brightness,
            self._random_contrast,
            self._random_saturation,
        ])
        return self
    
    def add_weather_transforms(self):
        """Add weather simulation."""
        self.transforms.extend([
            self._add_haze,
            self._add_shadows,
        ])
        return self
    
    def augment(
        self, 
        image, 
        mask: Optional[Any] = None,
        num_variants: int = 5
    ) -> List[Tuple[Any, Optional[Any]]]:
        """
        Generate augmented variants of image.
        
        Args:
            image: Input image (numpy array)
            mask: Optional segmentation mask
            num_variants: Number of variants to generate
            
        Returns:
            List of (image, mask) tuples
        """
        import numpy as np
        
        np.random.seed(self.seed)
        results = [(image.copy(), mask.copy() if mask is not None else None)]
        
        for i in range(num_variants):
            aug_img = image.copy()
            aug_mask = mask.copy() if mask is not None else None
            
            # Apply random subset of transforms
            for transform in self.transforms:
                if np.random.random() > 0.5:
                    aug_img, aug_mask = transform(aug_img, aug_mask)
            
            results.append((aug_img, aug_mask))
        
        return results
    
    def _random_flip(self, img, mask):
        """Random horizontal/vertical flip."""
        import cv2
        import numpy as np
        
        flip_code = np.random.choice([-1, 0, 1])
        img = cv2.flip(img, flip_code)
        if mask is not None:
            mask = cv2.flip(mask, flip_code)
        return img, mask
    
    def _random_rotation(self, img, mask):
        """Random rotation (90 degree increments for efficiency)."""
        import cv2
        import numpy as np
        
        k = np.random.randint(0, 4)
        img = np.rot90(img, k)
        if mask is not None:
            mask = np.rot90(mask, k)
        return img, mask
    
    def _random_scale(self, img, mask):
        """Random scale (crop + resize)."""
        import cv2
        import numpy as np
        
        h, w = img.shape[:2]
        scale = np.random.uniform(0.8, 1.0)
        
        new_h, new_w = int(h * scale), int(w * scale)
        y = np.random.randint(0, h - new_h + 1)
        x = np.random.randint(0, w - new_w + 1)
        
        img = img[y:y+new_h, x:x+new_w]
        img = cv2.resize(img, (w, h))
        
        if mask is not None:
            mask = mask[y:y+new_h, x:x+new_w]
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        
        return img, mask
    
    def _random_brightness(self, img, mask):
        """Random brightness adjustment."""
        import cv2
        import numpy as np
        
        beta = np.random.randint(-30, 30)
        img = cv2.convertScaleAbs(img, alpha=1.0, beta=beta)
        return img, mask
    
    def _random_contrast(self, img, mask):
        """Random contrast adjustment."""
        import cv2
        import numpy as np
        
        alpha = np.random.uniform(0.8, 1.3)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
        return img, mask
    
    def _random_saturation(self, img, mask):
        """Random saturation adjustment."""
        import cv2
        import numpy as np
        
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] *= np.random.uniform(0.7, 1.3)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return img, mask
    
    def _add_haze(self, img, mask):
        """Add atmospheric haze effect."""
        import numpy as np
        
        haze_intensity = np.random.uniform(0.1, 0.3)
        haze_color = np.array([200, 200, 210], dtype=np.float32)
        
        img = img.astype(np.float32)
        img = img * (1 - haze_intensity) + haze_color * haze_intensity
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        return img, mask
    
    def _add_shadows(self, img, mask):
        """Add random shadow regions."""
        import cv2
        import numpy as np
        
        h, w = img.shape[:2]
        
        # Create random shadow polygon
        num_points = np.random.randint(3, 6)
        points = np.random.randint(0, min(h, w), (num_points, 2))
        
        shadow_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(shadow_mask, [points], 1.0)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (51, 51), 0)
        
        # Apply shadow
        shadow_intensity = np.random.uniform(0.3, 0.6)
        img = img.astype(np.float32)
        for c in range(3):
            img[:, :, c] = img[:, :, c] * (1 - shadow_mask * shadow_intensity)
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        return img, mask


class GroundingPreprocessor:
    """
    Preprocessing for grounding-based detection (SAM, GroundingDINO).
    
    Prepares images to maximize text-prompted detection accuracy.
    """
    
    def __init__(self):
        self.target_prompts = ["tree", "building", "vegetation", "road", "structure"]
    
    def preprocess_for_grounding(self, img) -> Dict[str, Any]:
        """
        Preprocess image for grounding models.
        
        Returns dict with:
        - processed_image: Enhanced image
        - attention_map: Regions likely to contain objects
        - recommended_prompts: Prompts based on image content
        """
        import cv2
        import numpy as np
        
        result = {
            "original": img.copy(),
            "processed_image": None,
            "attention_map": None,
            "recommended_prompts": [],
        }
        
        # 1. Enhance for grounding
        processed = self._enhance_for_detection(img)
        result["processed_image"] = processed
        
        # 2. Generate attention map (edges + color saliency)
        attention = self._generate_attention_map(img)
        result["attention_map"] = attention
        
        # 3. Analyze content for prompt recommendations
        result["recommended_prompts"] = self._analyze_content(img)
        
        return result
    
    def _enhance_for_detection(self, img):
        """Enhance image for better detection."""
        import cv2
        import numpy as np
        
        # CLAHE
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Sharpen
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel * 0.3 + np.eye(3) * 0.7)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def _generate_attention_map(self, img):
        """Generate saliency/attention map."""
        import cv2
        import numpy as np
        
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.GaussianBlur(edges.astype(np.float32), (21, 21), 0)
        
        # Color saliency (deviation from mean)
        mean_color = img.mean(axis=(0, 1))
        diff = np.abs(img.astype(np.float32) - mean_color).sum(axis=2)
        saliency = cv2.GaussianBlur(diff, (21, 21), 0)
        
        # Combine
        attention = edges * 0.5 + saliency * 0.5
        attention = (attention / attention.max() * 255).astype(np.uint8)
        
        return attention
    
    def _analyze_content(self, img) -> List[str]:
        """Analyze image content to recommend prompts."""
        import cv2
        import numpy as np
        
        prompts = []
        
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Check for vegetation (green)
        green_mask = (hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85) & (hsv[:, :, 1] > 40)
        if green_mask.sum() > img.shape[0] * img.shape[1] * 0.1:
            prompts.extend(["tree", "vegetation"])
        
        # Check for buildings (gray/brown, rectangular edges)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=30, maxLineGap=10)
        if lines is not None and len(lines) > 10:
            prompts.append("building")
            prompts.append("structure")
        
        # Check for roads (gray linear features)
        gray_mask = (hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 80) & (hsv[:, :, 2] < 180)
        if gray_mask.sum() > img.shape[0] * img.shape[1] * 0.05:
            prompts.append("road")
        
        return list(set(prompts)) if prompts else ["object"]


class MaskGenerator:
    """
    Generate segmentation masks from detections.
    
    For training custom models or refining detection.
    """
    
    def generate_mask_from_boxes(
        self,
        image_shape: Tuple[int, int],
        boxes: List[List[float]],
        labels: List[str],
    ):
        """
        Generate mask from bounding boxes.
        
        Args:
            image_shape: (height, width)
            boxes: List of [x1, y1, x2, y2]
            labels: List of class labels
            
        Returns:
            Segmentation mask
        """
        import numpy as np
        import cv2
        
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Map labels to class IDs
        label_to_id = {"tree": 1, "building": 2, "vegetation": 3, "road": 4}
        
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = [int(c) for c in box]
            class_id = label_to_id.get(label.lower(), 5)
            cv2.rectangle(mask, (x1, y1), (x2, y2), class_id, -1)
        
        return mask
    
    def refine_mask_with_grabcut(self, img, initial_mask):
        """
        Refine mask using GrabCut algorithm.
        """
        import cv2
        import numpy as np
        
        # Convert initial mask to GrabCut format
        gc_mask = np.where(initial_mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        
        # Run GrabCut
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        cv2.grabCut(img, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
        
        # Extract final mask
        final_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0)
        
        return final_mask.astype(np.uint8)
