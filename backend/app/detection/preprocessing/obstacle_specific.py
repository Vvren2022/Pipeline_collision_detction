# -*- coding: utf-8 -*-
"""
Obstacle-Specific Preprocessors

Specialized preprocessing techniques optimized for obstacle detection:
- Edge Enhancement for structure boundaries
- Small Object Enhancement
- Combined Obstacle Preprocessor
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import logging

from .base import PreProcessor

logger = logging.getLogger(__name__)


class EdgeEnhancer(PreProcessor):
    """
    Edge Enhancement for obstacle boundary detection.
    
    Enhances edges to make obstacle boundaries more distinct
    for detection models.
    """
    
    def __init__(
        self,
        name: str = "edge_enhance",
        method: str = "laplacian",  # "laplacian", "sobel", "canny", "scharr"
        strength: float = 0.5,
        blend_with_original: bool = True,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.method = method
        self.strength = strength
        self.blend_with_original = blend_with_original
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance edges in the image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        # Convert to grayscale for edge detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Detect edges based on method
        if self.method == "laplacian":
            edges = cv2.Laplacian(gray, cv2.CV_64F)
            edges = np.abs(edges)
        elif self.method == "sobel":
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobelx**2 + sobely**2)
        elif self.method == "scharr":
            scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
            scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
            edges = np.sqrt(scharrx**2 + scharry**2)
        elif self.method == "canny":
            edges = cv2.Canny(gray, 50, 150).astype(np.float64)
        else:
            edges = cv2.Laplacian(gray, cv2.CV_64F)
            edges = np.abs(edges)
        
        # Normalize edges
        if edges.max() > 0:
            edges = (edges / edges.max() * 255).astype(np.uint8)
        
        # Blend with original if requested
        if self.blend_with_original and len(image.shape) == 3:
            # Convert edges to 3 channels
            edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            result = cv2.addWeighted(
                image, 1.0,
                edges_3ch, self.strength,
                0
            )
        else:
            result = cv2.addWeighted(
                gray, 1.0,
                edges.astype(np.uint8), self.strength,
                0
            )
            if len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)
        
        logger.debug(f"Edge enhancement applied: method={self.method}")
        return result


class StructureEnhancer(PreProcessor):
    """
    Structure Enhancement for building and infrastructure detection.
    
    Uses morphological operations to enhance structural features
    like straight lines and regular shapes.
    """
    
    def __init__(
        self,
        name: str = "structure_enhance",
        line_length: int = 15,
        angle_count: int = 4,  # Number of angles to consider
        strength: float = 0.3,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.line_length = line_length
        self.angle_count = angle_count
        self.strength = strength
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance structural features."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Create directional kernels for line detection
        structure_response = np.zeros_like(gray, dtype=np.float32)
        
        for i in range(self.angle_count):
            angle = i * 180 / self.angle_count
            kernel = self._create_line_kernel(self.line_length, angle)
            
            # Apply morphological tophat to detect lines
            response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            structure_response = np.maximum(structure_response, response)
        
        # Normalize
        if structure_response.max() > 0:
            structure_response = (structure_response / structure_response.max() * 255)
        
        structure_response = structure_response.astype(np.uint8)
        
        # Blend with original
        if len(image.shape) == 3:
            struct_3ch = cv2.cvtColor(structure_response, cv2.COLOR_GRAY2RGB)
            result = cv2.addWeighted(
                image, 1.0,
                struct_3ch, self.strength,
                0
            )
        else:
            result = cv2.addWeighted(
                gray, 1.0,
                structure_response, self.strength,
                0
            )
        
        logger.debug(f"Structure enhancement applied: angles={self.angle_count}")
        return result
    
    def _create_line_kernel(self, length: int, angle: float) -> np.ndarray:
        """Create a line-shaped kernel at given angle."""
        import cv2
        
        kernel = np.zeros((length, length), dtype=np.uint8)
        center = length // 2
        
        # Calculate line endpoints
        rad = np.radians(angle)
        dx = int(np.cos(rad) * center)
        dy = int(np.sin(rad) * center)
        
        cv2.line(
            kernel,
            (center - dx, center - dy),
            (center + dx, center + dy),
            255, 1
        )
        
        return kernel


class SmallObjectEnhancer(PreProcessor):
    """
    Small Object Enhancement for detecting small obstacles.
    
    Uses techniques like super-resolution-inspired sharpening
    and local contrast enhancement to make small objects more visible.
    """
    
    def __init__(
        self,
        name: str = "small_object_enhance",
        upscale_factor: float = 1.5,
        sharpen_strength: float = 1.5,
        local_contrast_radius: int = 5,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.upscale_factor = upscale_factor
        self.sharpen_strength = sharpen_strength
        self.local_contrast_radius = local_contrast_radius
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance small objects in the image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        original_size = image.shape[:2]
        
        # Optional upscaling for very small objects
        if self.upscale_factor > 1.0:
            new_h = int(image.shape[0] * self.upscale_factor)
            new_w = int(image.shape[1] * self.upscale_factor)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Apply local contrast enhancement
        result = self._enhance_local_contrast(image)
        
        # Apply sharpening
        result = self._sharpen(result)
        
        # Downscale back if upscaled
        if self.upscale_factor > 1.0:
            result = cv2.resize(
                result, 
                (original_size[1], original_size[0]), 
                interpolation=cv2.INTER_AREA
            )
        
        logger.debug(f"Small object enhancement applied")
        return result
    
    def _enhance_local_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance local contrast."""
        import cv2
        
        if len(image.shape) == 3:
            # Convert to LAB
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            l = clahe.apply(l)
            
            # Merge and convert back
            lab = cv2.merge([l, a, b])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            result = clahe.apply(image)
        
        return result
    
    def _sharpen(self, image: np.ndarray) -> np.ndarray:
        """Apply sharpening."""
        import cv2
        
        # Unsharp masking
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(
            image, 1 + self.sharpen_strength,
            blurred, -self.sharpen_strength,
            0
        )
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)


class ContourEnhancer(PreProcessor):
    """
    Contour Enhancement for object boundary detection.
    
    Enhances object contours/boundaries to help segmentation models.
    """
    
    def __init__(
        self,
        name: str = "contour_enhance",
        low_threshold: int = 50,
        high_threshold: int = 150,
        dilation_size: int = 1,
        strength: float = 0.4,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.dilation_size = dilation_size
        self.strength = strength
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Enhance contours in the image."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Detect edges using Canny
        edges = cv2.Canny(
            filtered, 
            self.low_threshold, 
            self.high_threshold
        )
        
        # Dilate edges to make them more visible
        if self.dilation_size > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (self.dilation_size * 2 + 1, self.dilation_size * 2 + 1)
            )
            edges = cv2.dilate(edges, kernel)
        
        # Blend with original
        if len(image.shape) == 3:
            edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            result = cv2.addWeighted(
                image, 1.0,
                edges_3ch, self.strength,
                0
            )
        else:
            result = cv2.addWeighted(
                gray, 1.0,
                edges, self.strength,
                0
            )
        
        logger.debug(f"Contour enhancement applied")
        return result


class ObstaclePreprocessor(PreProcessor):
    """
    Combined Obstacle Preprocessor.
    
    A complete preprocessing pipeline optimized for obstacle detection,
    combining multiple techniques in the optimal order.
    """
    
    def __init__(
        self,
        name: str = "obstacle_preprocessor",
        enable_denoising: bool = True,
        enable_shadow_removal: bool = True,
        enable_contrast_enhancement: bool = True,
        enable_edge_enhancement: bool = True,
        enable_small_object_enhancement: bool = False,
        denoise_strength: float = 10.0,
        shadow_removal_strength: float = 0.3,
        contrast_clip_limit: float = 2.5,
        edge_strength: float = 0.3,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.enable_denoising = enable_denoising
        self.enable_shadow_removal = enable_shadow_removal
        self.enable_contrast_enhancement = enable_contrast_enhancement
        self.enable_edge_enhancement = enable_edge_enhancement
        self.enable_small_object_enhancement = enable_small_object_enhancement
        self.denoise_strength = denoise_strength
        self.shadow_removal_strength = shadow_removal_strength
        self.contrast_clip_limit = contrast_clip_limit
        self.edge_strength = edge_strength
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Apply complete obstacle preprocessing pipeline."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        result = self.ensure_uint8(image)
        
        # Step 1: Noise reduction (preserves edges)
        if self.enable_denoising:
            result = cv2.bilateralFilter(
                result, d=9,
                sigmaColor=self.denoise_strength * 7.5,
                sigmaSpace=self.denoise_strength * 7.5
            )
        
        # Step 2: Shadow removal
        if self.enable_shadow_removal:
            result = self._remove_shadows(result)
        
        # Step 3: Contrast enhancement (CLAHE)
        if self.enable_contrast_enhancement:
            result = self._enhance_contrast(result)
        
        # Step 4: Edge enhancement
        if self.enable_edge_enhancement:
            result = self._enhance_edges(result)
        
        # Step 5: Small object enhancement (optional, increases processing time)
        if self.enable_small_object_enhancement:
            result = self._enhance_small_objects(result)
        
        logger.debug("Obstacle preprocessing pipeline completed")
        return result
    
    def _remove_shadows(self, image: np.ndarray) -> np.ndarray:
        """Remove shadows using LAB color space."""
        import cv2
        
        if len(image.shape) != 3:
            return image
        
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Compute median as background illumination estimate
        median = np.median(l)
        
        # Adjust L channel
        l_adjusted = l.astype(np.float32)
        l_adjusted = l_adjusted + (median - l_adjusted) * self.shadow_removal_strength
        l_adjusted = np.clip(l_adjusted, 0, 255).astype(np.uint8)
        
        lab = cv2.merge([l_adjusted, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement."""
        import cv2
        
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(
                clipLimit=self.contrast_clip_limit,
                tileGridSize=(8, 8)
            )
            l = clahe.apply(l)
            
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(
                clipLimit=self.contrast_clip_limit,
                tileGridSize=(8, 8)
            )
            return clahe.apply(image)
    
    def _enhance_edges(self, image: np.ndarray) -> np.ndarray:
        """Apply unsharp masking for edge enhancement."""
        import cv2
        
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(
            image, 1 + self.edge_strength,
            blurred, -self.edge_strength,
            0
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    def _enhance_small_objects(self, image: np.ndarray) -> np.ndarray:
        """Enhance small objects with local processing."""
        import cv2
        
        # Apply localized sharpening
        kernel = np.array([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        
        sharpened = cv2.filter2D(image, -1, kernel)
        
        # Blend with original
        result = cv2.addWeighted(image, 0.7, sharpened, 0.3, 0)
        return np.clip(result, 0, 255).astype(np.uint8)


class VegetationObstaclePreprocessor(PreProcessor):
    """
    Specialized preprocessor for detecting obstacles in vegetation-heavy areas.
    
    Enhances contrast between vegetation and non-vegetation obstacles.
    """
    
    def __init__(
        self,
        name: str = "vegetation_obstacle_preprocessor",
        green_suppression: float = 0.3,
        contrast_boost: float = 1.5,
        enabled: bool = True
    ):
        super().__init__(name=name, enabled=enabled)
        self.green_suppression = green_suppression
        self.contrast_boost = contrast_boost
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Process image to highlight non-vegetation obstacles."""
        import cv2
        
        if not self.validate_image(image):
            return image
        
        image = self.ensure_uint8(image)
        
        if len(image.shape) != 3:
            return image
        
        # Convert to HSV to identify vegetation
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Create vegetation mask (green hue range)
        green_mask = ((h >= 35) & (h <= 85) & (s > 40)).astype(np.float32)
        
        # Suppress green channel in vegetation areas
        result = image.astype(np.float32)
        
        # Reduce green channel where vegetation is detected
        result[:, :, 1] = result[:, :, 1] * (1 - green_mask * self.green_suppression)
        
        # Boost contrast in non-vegetation areas
        non_veg_mask = 1 - green_mask
        for c in range(3):
            channel = result[:, :, c]
            mean = np.mean(channel)
            channel_boosted = mean + (channel - mean) * self.contrast_boost
            result[:, :, c] = (
                channel * green_mask + 
                channel_boosted * non_veg_mask
            )
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        logger.debug("Vegetation obstacle preprocessing applied")
        return result
