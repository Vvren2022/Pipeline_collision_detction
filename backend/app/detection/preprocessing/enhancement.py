# -*- coding: utf-8 -*-
"""
Image Enhancement Preprocessors

Core enhancement techniques:
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Gamma Correction
- Contrast/Brightness Adjustment
- Unsharp Masking
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import logging

from .base import PreProcessor

logger = logging.getLogger(__name__)


class CLAHEEnhancer(PreProcessor):
    """
    Contrast Limited Adaptive Histogram Equalization.
    
    CLAHE improves local contrast while limiting noise amplification.
    Excellent for aerial imagery with varying lighting conditions.
    
    Key benefits:
    - Enhances details in shadows without over-brightening highlights
    - Works on local regions (tiles) for better results
    - Clip limit prevents noise amplification
    """
    
    def __init__(
        self,
        name: str = "clahe",
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE to image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Convert to LAB color space for better results
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Work in LAB space - apply CLAHE only to L channel
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            
            # Create CLAHE object
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=self.tile_grid_size
            )
            
            # Apply to L channel
            l_enhanced = clahe.apply(l_channel)
            
            # Merge back
            lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
            result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
            
        else:
            # Grayscale
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=self.tile_grid_size
            )
            result = clahe.apply(image)
        
        logger.debug(f"CLAHE applied with clip_limit={self.clip_limit}")
        return result


class GammaCorrection(PreProcessor):
    """
    Gamma Correction for brightness/exposure adjustment.
    
    gamma < 1.0: Brightens image (good for dark/underexposed images)
    gamma = 1.0: No change
    gamma > 1.0: Darkens image (good for overexposed images)
    
    Can auto-detect optimal gamma based on image brightness.
    """
    
    def __init__(
        self,
        name: str = "gamma",
        gamma: float = 1.0,
        auto: bool = True,
        target_brightness: float = 128.0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.gamma = gamma
        self.auto = auto
        self.target_brightness = target_brightness
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply gamma correction."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        gamma = self.gamma
        
        # Auto-detect optimal gamma
        if self.auto:
            gamma = self._calculate_auto_gamma(image)
        
        if abs(gamma - 1.0) < 0.01:
            return image  # No correction needed
        
        # Build lookup table for efficiency
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype(np.uint8)
        
        result = cv2.LUT(image, table)
        
        logger.debug(f"Gamma correction applied: {gamma:.2f}")
        return result
    
    def _calculate_auto_gamma(self, image: np.ndarray) -> float:
        """Calculate optimal gamma based on image brightness."""
        import cv2
        
        # Get mean brightness
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        mean_brightness = np.mean(gray)
        
        # Calculate gamma to reach target brightness
        # Formula: target = current ^ (1/gamma)
        if mean_brightness < 1:
            return 1.0
        
        gamma = np.log(self.target_brightness / 255.0) / np.log(mean_brightness / 255.0)
        
        # Clamp to reasonable range
        gamma = np.clip(gamma, 0.5, 2.5)
        
        return float(gamma)


class ContrastBrightnessAdjuster(PreProcessor):
    """
    Adjust contrast and brightness linearly.
    
    output = alpha * input + beta
    
    alpha: Contrast (1.0 = no change, >1 = more contrast)
    beta: Brightness (-127 to +127)
    """
    
    def __init__(
        self,
        name: str = "contrast_brightness",
        alpha: float = 1.0,
        beta: float = 0.0,
        auto_contrast: bool = False,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.alpha = alpha
        self.beta = beta
        self.auto_contrast = auto_contrast
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply contrast and brightness adjustment."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        alpha = self.alpha
        beta = self.beta
        
        if self.auto_contrast:
            alpha, beta = self._calculate_auto_adjustment(image)
        
        # Apply adjustment
        result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        logger.debug(f"Contrast/brightness adjusted: alpha={alpha:.2f}, beta={beta:.1f}")
        return result
    
    def _calculate_auto_adjustment(
        self, 
        image: np.ndarray
    ) -> Tuple[float, float]:
        """Calculate optimal contrast/brightness."""
        import cv2
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Use percentile-based contrast stretching
        p1 = np.percentile(gray, 1)
        p99 = np.percentile(gray, 99)
        
        # Calculate alpha (contrast) to stretch to full range
        if p99 - p1 > 0:
            alpha = 255.0 / (p99 - p1)
        else:
            alpha = 1.0
        
        # Calculate beta (brightness) to center
        beta = -p1 * alpha
        
        # Clamp
        alpha = np.clip(alpha, 0.5, 3.0)
        beta = np.clip(beta, -100, 100)
        
        return float(alpha), float(beta)


class UnsharpMask(PreProcessor):
    """
    Unsharp Masking for edge enhancement.
    
    Sharpens edges while preserving smooth regions.
    Good for enhancing structure boundaries in aerial imagery.
    """
    
    def __init__(
        self,
        name: str = "unsharp_mask",
        sigma: float = 1.0,
        strength: float = 1.5,
        threshold: int = 0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.sigma = sigma
        self.strength = strength
        self.threshold = threshold
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply unsharp masking."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Create blurred version
        blurred = cv2.GaussianBlur(
            image, 
            (0, 0), 
            self.sigma
        )
        
        # Unsharp mask formula: sharpened = original + (original - blurred) * strength
        # Using cv2.addWeighted for efficiency
        sharpened = cv2.addWeighted(
            image, 1.0 + self.strength,
            blurred, -self.strength,
            0
        )
        
        # Apply threshold (only sharpen pixels above threshold difference)
        if self.threshold > 0:
            diff = cv2.absdiff(image, blurred)
            mask = diff > self.threshold
            result = np.where(mask, sharpened, image)
        else:
            result = sharpened
        
        logger.debug(f"Unsharp mask applied: sigma={self.sigma}, strength={self.strength}")
        return result.astype(np.uint8)


class AdaptiveContrastEnhancer(PreProcessor):
    """
    Adaptive contrast enhancement based on local statistics.
    
    Enhances contrast differently in different regions based on
    local mean and standard deviation.
    """
    
    def __init__(
        self,
        name: str = "adaptive_contrast",
        block_size: int = 32,
        clip_limit: float = 3.0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.block_size = block_size
        self.clip_limit = clip_limit
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive contrast enhancement."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if len(image.shape) == 3:
            # Process each channel separately
            channels = cv2.split(image)
            enhanced_channels = [
                self._enhance_channel(ch) for ch in channels
            ]
            result = cv2.merge(enhanced_channels)
        else:
            result = self._enhance_channel(image)
        
        return result
    
    def _enhance_channel(self, channel: np.ndarray) -> np.ndarray:
        """Enhance single channel."""
        import cv2
        
        # Calculate local mean and std
        kernel_size = (self.block_size, self.block_size)
        
        local_mean = cv2.blur(channel.astype(np.float32), kernel_size)
        local_sq_mean = cv2.blur((channel.astype(np.float32) ** 2), kernel_size)
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0))
        
        # Avoid division by zero
        local_std = np.maximum(local_std, 1.0)
        
        # Normalize by local statistics
        normalized = (channel.astype(np.float32) - local_mean) / local_std
        
        # Clip and rescale
        normalized = np.clip(normalized, -self.clip_limit, self.clip_limit)
        
        # Map back to 0-255
        result = ((normalized / self.clip_limit + 1) / 2 * 255).astype(np.uint8)
        
        return result
