# -*- coding: utf-8 -*-
"""
Color Enhancement Preprocessors

Techniques for enhancing color information:
- HSV Enhancement (saturation/value boost)
- Vegetation Enhancement (green channel boost)
- Color Normalization
- White Balance Correction
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import logging

from .base import PreProcessor

logger = logging.getLogger(__name__)


class HSVEnhancer(PreProcessor):
    """
    Enhance image using HSV color space.
    
    Boosts saturation for better color separation and
    adjusts value for brightness normalization.
    
    Particularly effective for:
    - Vegetation detection (boosted greens)
    - Object separation in complex scenes
    """
    
    def __init__(
        self,
        name: str = "hsv_enhance",
        saturation_scale: float = 1.2,
        value_scale: float = 1.0,
        hue_shift: int = 0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.saturation_scale = saturation_scale
        self.value_scale = value_scale
        self.hue_shift = hue_shift
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply HSV enhancement."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        image = self.ensure_rgb(image)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Split channels
        h, s, v = cv2.split(hsv)
        
        # Apply hue shift (wrap around)
        if self.hue_shift != 0:
            h = (h + self.hue_shift) % 180
        
        # Scale saturation
        if self.saturation_scale != 1.0:
            s = s * self.saturation_scale
            s = np.clip(s, 0, 255)
        
        # Scale value
        if self.value_scale != 1.0:
            v = v * self.value_scale
            v = np.clip(v, 0, 255)
        
        # Merge and convert back
        hsv_enhanced = cv2.merge([h, s, v]).astype(np.uint8)
        result = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)
        
        logger.debug(f"HSV enhanced: sat={self.saturation_scale}, val={self.value_scale}")
        return result


class VegetationEnhancer(PreProcessor):
    """
    Enhance vegetation (green) in aerial imagery.
    
    Uses multiple techniques:
    - Green channel amplification
    - Vegetation index calculation
    - Selective saturation boost for greens
    
    Optimized for tree and vegetation detection.
    """
    
    def __init__(
        self,
        name: str = "vegetation_enhance",
        green_boost: float = 1.3,
        saturation_boost: float = 1.2,
        use_vegetation_index: bool = False,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.green_boost = green_boost
        self.saturation_boost = saturation_boost
        self.use_vegetation_index = use_vegetation_index
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance vegetation in image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        image = self.ensure_rgb(image)
        
        # Method 1: Direct green channel boost
        result = image.astype(np.float32)
        
        # Boost green channel
        result[:, :, 1] = result[:, :, 1] * self.green_boost
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        # Method 2: Selective saturation boost for green hues
        if self.saturation_boost != 1.0:
            result = self._boost_green_saturation(result)
        
        # Method 3: Optional vegetation index overlay
        if self.use_vegetation_index:
            result = self._apply_vegetation_index(result, image)
        
        logger.debug(f"Vegetation enhanced: green_boost={self.green_boost}")
        return result
    
    def _boost_green_saturation(self, image: np.ndarray) -> np.ndarray:
        """Selectively boost saturation for green hues."""
        import cv2
        
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Create mask for green hues (roughly 35-85 in OpenCV HSV)
        green_mask = ((h >= 35) & (h <= 85)).astype(np.float32)
        
        # Smooth the mask
        green_mask = cv2.GaussianBlur(green_mask, (5, 5), 0)
        
        # Apply saturation boost only to green regions
        s_float = s.astype(np.float32)
        s_boosted = s_float * (1 + (self.saturation_boost - 1) * green_mask)
        s_boosted = np.clip(s_boosted, 0, 255).astype(np.uint8)
        
        hsv_result = cv2.merge([h, s_boosted, v])
        return cv2.cvtColor(hsv_result, cv2.COLOR_HSV2RGB)
    
    def _apply_vegetation_index(
        self, 
        enhanced: np.ndarray, 
        original: np.ndarray
    ) -> np.ndarray:
        """Apply Excess Green Index (ExG) enhancement."""
        
        # Calculate Excess Green Index: ExG = 2*G - R - B
        r = original[:, :, 0].astype(np.float32)
        g = original[:, :, 1].astype(np.float32)
        b = original[:, :, 2].astype(np.float32)
        
        # Normalize
        total = r + g + b + 1e-6
        r_norm = r / total
        g_norm = g / total
        b_norm = b / total
        
        # ExG index
        exg = 2 * g_norm - r_norm - b_norm
        exg = np.clip((exg + 1) / 2, 0, 1)  # Normalize to 0-1
        
        # Blend with enhanced image
        exg_3ch = np.stack([exg] * 3, axis=-1)
        result = (enhanced.astype(np.float32) * (0.7 + 0.3 * exg_3ch))
        
        return np.clip(result, 0, 255).astype(np.uint8)


class ColorNormalizer(PreProcessor):
    """
    Normalize color distribution.
    
    Ensures consistent color representation across different
    images by normalizing to a standard distribution.
    """
    
    def __init__(
        self,
        name: str = "color_normalize",
        method: str = "minmax",  # "minmax", "zscore", "percentile"
        target_range: Tuple[int, int] = (0, 255),
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.method = method
        self.target_range = target_range
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Normalize image colors."""
        
        if not self.validate_image(image):
            return image
        
        image_float = image.astype(np.float32)
        
        if self.method == "minmax":
            result = self._minmax_normalize(image_float)
        elif self.method == "zscore":
            result = self._zscore_normalize(image_float)
        elif self.method == "percentile":
            result = self._percentile_normalize(image_float)
        else:
            result = image
        
        logger.debug(f"Color normalized using {self.method}")
        return result.astype(np.uint8)
    
    def _minmax_normalize(self, image: np.ndarray) -> np.ndarray:
        """Min-max normalization to target range."""
        
        min_val = image.min()
        max_val = image.max()
        
        if max_val - min_val > 0:
            normalized = (image - min_val) / (max_val - min_val)
        else:
            normalized = image / 255.0
        
        # Scale to target range
        target_min, target_max = self.target_range
        result = normalized * (target_max - target_min) + target_min
        
        return np.clip(result, 0, 255)
    
    def _zscore_normalize(self, image: np.ndarray) -> np.ndarray:
        """Z-score normalization (per channel)."""
        
        result = np.zeros_like(image)
        
        for i in range(image.shape[-1] if len(image.shape) == 3 else 1):
            if len(image.shape) == 3:
                channel = image[:, :, i]
            else:
                channel = image
            
            mean = channel.mean()
            std = channel.std() + 1e-6
            
            normalized = (channel - mean) / std
            # Map to 0-255 assuming values within ±3 std
            scaled = (normalized + 3) / 6 * 255
            
            if len(image.shape) == 3:
                result[:, :, i] = np.clip(scaled, 0, 255)
            else:
                result = np.clip(scaled, 0, 255)
        
        return result
    
    def _percentile_normalize(self, image: np.ndarray) -> np.ndarray:
        """Percentile-based normalization (robust to outliers)."""
        
        p1 = np.percentile(image, 1)
        p99 = np.percentile(image, 99)
        
        if p99 - p1 > 0:
            normalized = (image - p1) / (p99 - p1)
        else:
            normalized = image / 255.0
        
        target_min, target_max = self.target_range
        result = normalized * (target_max - target_min) + target_min
        
        return np.clip(result, 0, 255)


class WhiteBalanceCorrector(PreProcessor):
    """
    Correct white balance for color consistency.
    
    Uses Gray World assumption or custom reference point.
    Important for aerial imagery with varying lighting.
    """
    
    def __init__(
        self,
        name: str = "white_balance",
        method: str = "gray_world",  # "gray_world", "white_patch", "custom"
        reference_white: Optional[Tuple[int, int, int]] = None,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.method = method
        self.reference_white = reference_white
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply white balance correction."""
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        image = self.ensure_rgb(image)
        
        if self.method == "gray_world":
            result = self._gray_world(image)
        elif self.method == "white_patch":
            result = self._white_patch(image)
        elif self.method == "custom" and self.reference_white:
            result = self._custom_balance(image)
        else:
            result = image
        
        logger.debug(f"White balance corrected using {self.method}")
        return result
    
    def _gray_world(self, image: np.ndarray) -> np.ndarray:
        """Gray World assumption: average color should be gray."""
        
        image_float = image.astype(np.float32)
        
        # Calculate per-channel means
        avg_r = image_float[:, :, 0].mean()
        avg_g = image_float[:, :, 1].mean()
        avg_b = image_float[:, :, 2].mean()
        
        # Calculate global average
        avg_gray = (avg_r + avg_g + avg_b) / 3
        
        # Calculate scaling factors
        scale_r = avg_gray / (avg_r + 1e-6)
        scale_g = avg_gray / (avg_g + 1e-6)
        scale_b = avg_gray / (avg_b + 1e-6)
        
        # Apply correction
        result = image_float.copy()
        result[:, :, 0] *= scale_r
        result[:, :, 1] *= scale_g
        result[:, :, 2] *= scale_b
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def _white_patch(self, image: np.ndarray) -> np.ndarray:
        """White Patch algorithm: brightest pixels should be white."""
        
        image_float = image.astype(np.float32)
        
        # Find max values per channel (using percentile for robustness)
        max_r = np.percentile(image_float[:, :, 0], 99)
        max_g = np.percentile(image_float[:, :, 1], 99)
        max_b = np.percentile(image_float[:, :, 2], 99)
        
        # Scale to make max values equal to 255
        result = image_float.copy()
        result[:, :, 0] *= 255 / (max_r + 1e-6)
        result[:, :, 1] *= 255 / (max_g + 1e-6)
        result[:, :, 2] *= 255 / (max_b + 1e-6)
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def _custom_balance(self, image: np.ndarray) -> np.ndarray:
        """Custom white balance using reference point."""
        
        if not self.reference_white:
            return image
        
        image_float = image.astype(np.float32)
        ref_r, ref_g, ref_b = self.reference_white
        
        # Calculate scaling to make reference point white
        scale_r = 255 / (ref_r + 1e-6)
        scale_g = 255 / (ref_g + 1e-6)
        scale_b = 255 / (ref_b + 1e-6)
        
        result = image_float.copy()
        result[:, :, 0] *= scale_r
        result[:, :, 1] *= scale_g
        result[:, :, 2] *= scale_b
        
        return np.clip(result, 0, 255).astype(np.uint8)
