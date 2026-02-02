# -*- coding: utf-8 -*-
"""
Shadow Correction Preprocessors

Techniques for handling shadows in aerial imagery:
- Shadow Detection
- Shadow Removal/Compensation
- Illumination Normalization
- Retinex-based Enhancement
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import logging

from .base import PreProcessor

logger = logging.getLogger(__name__)


class ShadowDetector(PreProcessor):
    """
    Detect shadow regions in image.
    
    Uses multiple cues:
    - Low brightness in LAB L channel
    - High saturation (shadows often appear bluish)
    - Local contrast patterns
    
    Returns a shadow mask that can be used by other processors.
    """
    
    def __init__(
        self,
        name: str = "shadow_detect",
        brightness_threshold: float = 0.3,
        saturation_threshold: float = 0.1,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.brightness_threshold = brightness_threshold
        self.saturation_threshold = saturation_threshold
        self._last_mask: Optional[np.ndarray] = None
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Detect shadows and return original image (stores mask internally)."""
        
        if not self.validate_image(image):
            return image
        
        self._last_mask = self._detect_shadows(image)
        
        return image  # Return original, mask stored for later use
    
    def get_shadow_mask(self) -> Optional[np.ndarray]:
        """Get the detected shadow mask."""
        return self._last_mask
    
    def _detect_shadows(self, image: np.ndarray) -> np.ndarray:
        """Detect shadow regions using LAB color space."""
        import cv2
        
        image = self.ensure_uint8(image)
        
        # Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0].astype(np.float32) / 255.0
        
        # Convert to HSV for saturation
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        s_channel = hsv[:, :, 1].astype(np.float32) / 255.0
        
        # Shadow detection criteria
        # 1. Low brightness
        dark_mask = l_channel < self.brightness_threshold
        
        # 2. Not too low saturation (very dark areas have low saturation)
        sat_mask = s_channel > self.saturation_threshold
        
        # Combine masks
        shadow_mask = (dark_mask & sat_mask).astype(np.uint8)
        
        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
        
        # Smooth edges
        shadow_mask = cv2.GaussianBlur(shadow_mask.astype(np.float32), (7, 7), 0)
        
        logger.debug(f"Shadow detection: {(shadow_mask > 0.5).sum()} shadow pixels")
        return shadow_mask


class ShadowRemover(PreProcessor):
    """
    Remove or compensate for shadows in aerial imagery.
    
    Multiple methods available:
    - "adaptive": Adaptive histogram matching for shadow regions
    - "lab": LAB color space based compensation
    - "ratio": Ratio-based shadow removal
    """
    
    def __init__(
        self,
        name: str = "shadow_removal",
        method: str = "adaptive",
        threshold: float = 0.3,
        strength: float = 0.8,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.method = method
        self.threshold = threshold
        self.strength = strength
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Remove shadows from image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if self.method == "adaptive":
            result = self._adaptive_removal(image)
        elif self.method == "lab":
            result = self._lab_removal(image)
        elif self.method == "ratio":
            result = self._ratio_removal(image)
        else:
            result = self._adaptive_removal(image)
        
        logger.debug(f"Shadow removal applied using {self.method}")
        return result
    
    def _adaptive_removal(self, image: np.ndarray) -> np.ndarray:
        """Adaptive shadow removal using local histogram matching."""
        import cv2
        
        # Detect shadow regions
        shadow_mask = self._detect_shadows(image)
        
        # Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        
        # Calculate statistics for shadow and non-shadow regions
        non_shadow_mask = shadow_mask < 0.5
        shadow_region_mask = shadow_mask > 0.5
        
        if non_shadow_mask.sum() < 100 or shadow_region_mask.sum() < 100:
            return image  # Not enough data
        
        # Get mean brightness of non-shadow regions
        mean_light = l_channel[non_shadow_mask].mean()
        mean_shadow = l_channel[shadow_region_mask].mean()
        
        if mean_shadow < 1:
            return image
        
        # Calculate correction factor
        correction_factor = mean_light / mean_shadow
        correction_factor = np.clip(correction_factor, 1.0, 2.5)
        
        # Apply correction with smooth blending
        l_corrected = l_channel.copy()
        
        # Gradual correction based on shadow mask intensity
        correction_map = 1 + (correction_factor - 1) * shadow_mask * self.strength
        l_corrected = l_channel * correction_map
        l_corrected = np.clip(l_corrected, 0, 255)
        
        # Merge back
        lab[:, :, 0] = l_corrected.astype(np.uint8)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return result
    
    def _lab_removal(self, image: np.ndarray) -> np.ndarray:
        """LAB-based shadow removal."""
        import cv2
        
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_channel)
        
        # Merge and convert back
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        
        return result
    
    def _ratio_removal(self, image: np.ndarray) -> np.ndarray:
        """Ratio-based shadow removal using intrinsic image decomposition."""
        import cv2
        
        # Convert to float
        image_float = image.astype(np.float32) / 255.0 + 1e-6
        
        # Calculate log image
        log_image = np.log(image_float)
        
        # Estimate illumination using bilateral filter (smooth but edge-preserving)
        illumination = cv2.bilateralFilter(
            log_image.astype(np.float32), 
            d=9, 
            sigmaColor=75, 
            sigmaSpace=75
        )
        
        # Reflectance = image / illumination (in log space: subtraction)
        reflectance = log_image - illumination * self.strength
        
        # Convert back
        result = np.exp(reflectance) * 255
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _detect_shadows(self, image: np.ndarray) -> np.ndarray:
        """Internal shadow detection."""
        import cv2
        
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0].astype(np.float32) / 255.0
        
        # Simple threshold-based detection
        shadow_mask = (l_channel < self.threshold).astype(np.float32)
        
        # Smooth
        shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 0)
        
        return shadow_mask


class IlluminationNormalizer(PreProcessor):
    """
    Normalize illumination across the image.
    
    Removes large-scale illumination variations while preserving
    local details. Good for images with uneven lighting.
    """
    
    def __init__(
        self,
        name: str = "illumination_norm",
        kernel_size: int = 51,
        method: str = "division",  # "division", "subtraction"
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.kernel_size = kernel_size
        self.method = method
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Normalize illumination."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Ensure kernel size is odd
        k_size = self.kernel_size
        if k_size % 2 == 0:
            k_size += 1
        
        # Estimate illumination using large Gaussian blur
        illumination = cv2.GaussianBlur(
            image.astype(np.float32), 
            (k_size, k_size), 
            0
        )
        
        if self.method == "division":
            # Divide by illumination
            result = image.astype(np.float32) / (illumination + 1e-6) * 128
        else:
            # Subtract illumination
            result = image.astype(np.float32) - illumination + 128
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        logger.debug(f"Illumination normalized using {self.method}")
        return result


class RetinexEnhancer(PreProcessor):
    """
    Multi-Scale Retinex for illumination normalization.
    
    Retinex theory separates reflectance from illumination,
    providing robust shadow handling and color constancy.
    
    Implements:
    - Single-Scale Retinex (SSR)
    - Multi-Scale Retinex (MSR)
    - Multi-Scale Retinex with Color Restoration (MSRCR)
    """
    
    def __init__(
        self,
        name: str = "retinex",
        method: str = "msrcr",  # "ssr", "msr", "msrcr"
        scales: Tuple[int, ...] = (15, 80, 250),
        gain: float = 128.0,
        offset: float = 128.0,
        color_restore: float = 125.0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.method = method
        self.scales = scales
        self.gain = gain
        self.offset = offset
        self.color_restore = color_restore
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply Retinex enhancement."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        image_float = image.astype(np.float32) + 1.0  # Avoid log(0)
        
        if self.method == "ssr":
            result = self._single_scale_retinex(image_float, self.scales[0])
        elif self.method == "msr":
            result = self._multi_scale_retinex(image_float)
        elif self.method == "msrcr":
            result = self._msrcr(image_float)
        else:
            result = self._multi_scale_retinex(image_float)
        
        logger.debug(f"Retinex {self.method} applied with scales {self.scales}")
        return result
    
    def _single_scale_retinex(
        self, 
        image: np.ndarray, 
        sigma: int
    ) -> np.ndarray:
        """Single-Scale Retinex."""
        import cv2
        
        # Gaussian blur (illumination estimation)
        blur = cv2.GaussianBlur(image, (0, 0), sigma)
        
        # Retinex: log(image) - log(blur)
        retinex = np.log10(image) - np.log10(blur + 1.0)
        
        # Scale and offset
        result = retinex * self.gain + self.offset
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _multi_scale_retinex(self, image: np.ndarray) -> np.ndarray:
        """Multi-Scale Retinex - average of multiple scales."""
        import cv2
        
        retinex = np.zeros_like(image)
        
        for sigma in self.scales:
            blur = cv2.GaussianBlur(image, (0, 0), sigma)
            retinex += np.log10(image) - np.log10(blur + 1.0)
        
        # Average
        retinex /= len(self.scales)
        
        # Scale and offset
        result = retinex * self.gain + self.offset
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def _msrcr(self, image: np.ndarray) -> np.ndarray:
        """Multi-Scale Retinex with Color Restoration."""
        import cv2
        
        # Multi-scale retinex
        retinex = np.zeros_like(image)
        
        for sigma in self.scales:
            blur = cv2.GaussianBlur(image, (0, 0), sigma)
            retinex += np.log10(image) - np.log10(blur + 1.0)
        
        retinex /= len(self.scales)
        
        # Color restoration
        # C = beta * log(alpha * I_i) where alpha = 125, beta = 46
        intensity = np.sum(image, axis=2, keepdims=True) / 3.0
        color_restore = np.log10(self.color_restore * image / (intensity + 1.0) + 1.0)
        
        # Apply color restoration
        retinex_colored = retinex * color_restore
        
        # Scale and offset
        result = retinex_colored * self.gain + self.offset
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
