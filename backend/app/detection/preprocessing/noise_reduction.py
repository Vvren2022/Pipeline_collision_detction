# -*- coding: utf-8 -*-
"""
Noise Reduction Preprocessors

Techniques for reducing noise while preserving edges:
- Bilateral Filter
- Gaussian Blur
- Median Filter
- Morphological Denoising
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import logging

from .base import PreProcessor

logger = logging.getLogger(__name__)


class BilateralFilter(PreProcessor):
    """
    Bilateral Filter for edge-preserving noise reduction.
    
    Smooths the image while preserving edges by considering
    both spatial distance and intensity difference.
    
    Best for:
    - Reducing noise without blurring edges
    - Pre-processing before edge detection
    """
    
    def __init__(
        self,
        name: str = "bilateral",
        d: int = 9,
        sigma_color: float = 75.0,
        sigma_space: float = 75.0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply bilateral filter."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        result = cv2.bilateralFilter(
            image,
            d=self.d,
            sigmaColor=self.sigma_color,
            sigmaSpace=self.sigma_space
        )
        
        logger.debug(f"Bilateral filter applied: d={self.d}")
        return result


class GaussianBlur(PreProcessor):
    """
    Gaussian Blur for general noise reduction.
    
    Simple and fast but blurs edges.
    Use bilateral filter for edge-preserving smoothing.
    """
    
    def __init__(
        self,
        name: str = "gaussian_blur",
        kernel_size: Tuple[int, int] = (5, 5),
        sigma: float = 0.0,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.kernel_size = kernel_size
        self.sigma = sigma
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Ensure kernel size is odd
        k_size = (
            self.kernel_size[0] if self.kernel_size[0] % 2 == 1 else self.kernel_size[0] + 1,
            self.kernel_size[1] if self.kernel_size[1] % 2 == 1 else self.kernel_size[1] + 1
        )
        
        result = cv2.GaussianBlur(image, k_size, self.sigma)
        
        logger.debug(f"Gaussian blur applied: kernel={k_size}")
        return result


class MedianFilter(PreProcessor):
    """
    Median Filter for salt-and-pepper noise removal.
    
    Excellent for removing impulse noise while preserving edges.
    """
    
    def __init__(
        self,
        name: str = "median",
        kernel_size: int = 5,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.kernel_size = kernel_size
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply median filter."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Ensure kernel size is odd
        k_size = self.kernel_size if self.kernel_size % 2 == 1 else self.kernel_size + 1
        
        result = cv2.medianBlur(image, k_size)
        
        logger.debug(f"Median filter applied: kernel={k_size}")
        return result


class MorphologicalDenoiser(PreProcessor):
    """
    Morphological operations for noise reduction.
    
    Uses opening (erosion then dilation) to remove small noise
    while preserving larger structures.
    """
    
    def __init__(
        self,
        name: str = "morphological_denoise",
        operation: str = "open",  # "open", "close", "gradient"
        kernel_size: int = 3,
        kernel_shape: str = "ellipse",  # "rect", "ellipse", "cross"
        iterations: int = 1,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.operation = operation
        self.kernel_size = kernel_size
        self.kernel_shape = kernel_shape
        self.iterations = iterations
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply morphological denoising."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Create kernel
        shape_map = {
            "rect": cv2.MORPH_RECT,
            "ellipse": cv2.MORPH_ELLIPSE,
            "cross": cv2.MORPH_CROSS
        }
        shape = shape_map.get(self.kernel_shape, cv2.MORPH_ELLIPSE)
        kernel = cv2.getStructuringElement(
            shape, 
            (self.kernel_size, self.kernel_size)
        )
        
        # Apply operation
        op_map = {
            "open": cv2.MORPH_OPEN,
            "close": cv2.MORPH_CLOSE,
            "gradient": cv2.MORPH_GRADIENT,
            "tophat": cv2.MORPH_TOPHAT,
            "blackhat": cv2.MORPH_BLACKHAT
        }
        op = op_map.get(self.operation, cv2.MORPH_OPEN)
        
        result = cv2.morphologyEx(
            image, op, kernel, 
            iterations=self.iterations
        )
        
        logger.debug(f"Morphological {self.operation} applied")
        return result


class NonLocalMeansDenoiser(PreProcessor):
    """
    Non-Local Means Denoising.
    
    Advanced denoising that considers similar patches in the image.
    Slower but produces excellent results for detailed images.
    """
    
    def __init__(
        self,
        name: str = "nlm_denoise",
        h: float = 10.0,  # Filter strength
        template_window_size: int = 7,
        search_window_size: int = 21,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.h = h
        self.template_window_size = template_window_size
        self.search_window_size = search_window_size
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply Non-Local Means denoising."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Color image
            result = cv2.fastNlMeansDenoisingColored(
                image,
                None,
                h=self.h,
                hForColorComponents=self.h,
                templateWindowSize=self.template_window_size,
                searchWindowSize=self.search_window_size
            )
        else:
            # Grayscale
            result = cv2.fastNlMeansDenoising(
                image,
                None,
                h=self.h,
                templateWindowSize=self.template_window_size,
                searchWindowSize=self.search_window_size
            )
        
        logger.debug(f"Non-Local Means denoising applied: h={self.h}")
        return result


class AdaptiveDenoiser(PreProcessor):
    """
    Adaptive denoising based on local noise estimation.
    
    Applies stronger denoising in noisy regions and lighter
    denoising in detailed regions.
    """
    
    def __init__(
        self,
        name: str = "adaptive_denoise",
        base_strength: float = 10.0,
        noise_sensitivity: float = 1.5,
        block_size: int = 16,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.base_strength = base_strength
        self.noise_sensitivity = noise_sensitivity
        self.block_size = block_size
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive denoising."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Estimate local noise variance
        noise_map = self._estimate_noise_map(image)
        
        # Apply variable-strength bilateral filter
        result = image.astype(np.float32)
        
        for y in range(0, image.shape[0], self.block_size):
            for x in range(0, image.shape[1], self.block_size):
                # Get block bounds
                y_end = min(y + self.block_size, image.shape[0])
                x_end = min(x + self.block_size, image.shape[1])
                
                # Get local noise level
                local_noise = noise_map[
                    y:y_end, x:x_end
                ].mean()
                
                # Calculate filter strength
                strength = self.base_strength * (1 + local_noise * self.noise_sensitivity)
                strength = min(strength, 150)  # Cap strength
                
                # Apply bilateral filter to block
                block = image[y:y_end, x:x_end]
                filtered = cv2.bilateralFilter(
                    block, d=5, 
                    sigmaColor=strength, 
                    sigmaSpace=strength
                )
                result[y:y_end, x:x_end] = filtered
        
        logger.debug("Adaptive denoising applied")
        return result.astype(np.uint8)
    
    def _estimate_noise_map(self, image: np.ndarray) -> np.ndarray:
        """Estimate noise variance map using Laplacian."""
        import cv2
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Laplacian gives high response in noisy regions
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Local variance of Laplacian as noise estimate
        kernel_size = self.block_size
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        mean = cv2.blur(laplacian, (kernel_size, kernel_size))
        sqr_mean = cv2.blur(laplacian ** 2, (kernel_size, kernel_size))
        variance = sqr_mean - mean ** 2
        
        # Normalize to 0-1
        variance = np.abs(variance)
        if variance.max() > 0:
            variance = variance / variance.max()
        
        return variance.astype(np.float32)
