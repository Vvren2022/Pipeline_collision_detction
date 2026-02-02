# -*- coding: utf-8 -*-
"""
Preprocessing Pipeline

Orchestrates multiple preprocessing steps in sequence.
"""

from typing import Dict, Any, Optional, List, Callable
import numpy as np
import logging
import time

from .base import PreProcessor, PreprocessingConfig, PreprocessingResult

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    Orchestrates multiple preprocessing steps.
    
    Steps are applied in order, with each step receiving
    the output of the previous step.
    
    Usage:
        pipeline = PreprocessingPipeline()
        pipeline.add(CLAHEEnhancer())
        pipeline.add(ShadowRemover())
        
        result = pipeline.process(image)
    """
    
    def __init__(
        self,
        name: str = "default",
        config: Optional[PreprocessingConfig] = None
    ):
        self.name = name
        self.config = config or PreprocessingConfig()
        self.steps: List[PreProcessor] = []
    
    def add(self, step: PreProcessor) -> "PreprocessingPipeline":
        """Add a preprocessing step. Returns self for chaining."""
        self.steps.append(step)
        return self
    
    def insert(self, index: int, step: PreProcessor) -> "PreprocessingPipeline":
        """Insert step at specific index."""
        self.steps.insert(index, step)
        return self
    
    def remove(self, name: str) -> bool:
        """Remove step by name."""
        for i, step in enumerate(self.steps):
            if step.name == name:
                self.steps.pop(i)
                return True
        return False
    
    def clear(self) -> None:
        """Remove all steps."""
        self.steps.clear()
    
    def process(
        self,
        image: np.ndarray,
        preserve_original: bool = False
    ) -> PreprocessingResult:
        """
        Apply all preprocessing steps to image.
        
        Args:
            image: Input image (H, W, C) in RGB format
            preserve_original: Keep copy of original image
            
        Returns:
            PreprocessingResult with processed image and metadata
        """
        if not self.config.enabled:
            return PreprocessingResult(
                image=image,
                original_image=image.copy() if preserve_original else None,
                original_shape=image.shape,
                final_shape=image.shape,
            )
        
        start_time = time.perf_counter()
        
        original = image.copy() if preserve_original else None
        original_shape = image.shape
        
        result_image = image
        steps_applied = []
        step_timings = {}
        
        for step in self.steps:
            if not step.enabled:
                continue
            
            try:
                step_start = time.perf_counter()
                result_image = step(result_image)
                step_time = (time.perf_counter() - step_start) * 1000
                
                steps_applied.append(step.name)
                step_timings[step.name] = step_time
                
                logger.debug(f"Applied {step.name} in {step_time:.1f}ms")
                
            except Exception as e:
                logger.error(f"Preprocessing step {step.name} failed: {e}")
                # Continue with other steps
        
        total_time = (time.perf_counter() - start_time) * 1000
        
        return PreprocessingResult(
            image=result_image,
            original_image=original,
            steps_applied=steps_applied,
            processing_time_ms=total_time,
            step_timings=step_timings,
            original_shape=original_shape,
            final_shape=result_image.shape,
        )
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Allow calling pipeline as function (returns just image)."""
        result = self.process(image)
        return result.image
    
    def __len__(self) -> int:
        return len(self.steps)
    
    def __repr__(self) -> str:
        step_names = [s.name for s in self.steps]
        return f"PreprocessingPipeline(name='{self.name}', steps={step_names})"


class AerialPreprocessingPipeline(PreprocessingPipeline):
    """
    Optimized preprocessing pipeline for aerial imagery.
    
    Pre-configured with steps for:
    1. Color normalization
    2. CLAHE contrast enhancement
    3. Shadow compensation
    4. HSV enhancement for vegetation
    """
    
    def __init__(
        self,
        config: Optional[PreprocessingConfig] = None,
        target: str = "general"  # "general", "vegetation", "buildings", "obstacles"
    ):
        super().__init__(name=f"aerial_{target}", config=config)
        self.target = target
        self._setup_steps()
    
    def _setup_steps(self):
        """Configure steps based on target."""
        # Import here to avoid circular imports
        from .enhancement import CLAHEEnhancer, GammaCorrection
        from .color_enhancement import ColorNormalizer, HSVEnhancer
        from .shadow_correction import ShadowRemover
        from .obstacle_specific import EdgeEnhancer
        
        config = self.config
        
        # Step 1: Always normalize colors
        if config.enable_color_normalization:
            self.add(ColorNormalizer(name="color_normalize"))
        
        # Step 2: CLAHE for local contrast
        if config.enable_clahe:
            self.add(CLAHEEnhancer(
                name="clahe",
                clip_limit=config.clahe_clip_limit,
                tile_grid_size=config.clahe_tile_size
            ))
        
        # Step 3: Shadow removal
        if config.enable_shadow_removal:
            self.add(ShadowRemover(
                name="shadow_removal",
                method=config.shadow_method,
                threshold=config.shadow_threshold
            ))
        
        # Step 4: HSV enhancement (especially for vegetation)
        if config.enable_hsv_enhancement:
            self.add(HSVEnhancer(
                name="hsv_enhance",
                saturation_scale=config.saturation_scale,
                value_scale=config.value_scale
            ))
        
        # Step 5: Edge enhancement (for buildings/structures)
        if config.enable_edge_enhancement:
            self.add(EdgeEnhancer(
                name="edge_enhance",
                strength=config.edge_strength
            ))
        
        # Step 6: Gamma correction if enabled
        if config.enable_gamma_correction:
            self.add(GammaCorrection(
                name="gamma",
                gamma=config.gamma_value,
                auto=config.auto_gamma
            ))
    
    @classmethod
    def for_obstacles(cls) -> "AerialPreprocessingPipeline":
        """Create pipeline optimized for obstacle detection."""
        config = PreprocessingConfig.for_obstacle_detection()
        return cls(config=config, target="obstacles")
    
    @classmethod
    def for_vegetation(cls) -> "AerialPreprocessingPipeline":
        """Create pipeline optimized for vegetation/tree detection."""
        config = PreprocessingConfig.for_vegetation_detection()
        return cls(config=config, target="vegetation")
    
    @classmethod
    def for_buildings(cls) -> "AerialPreprocessingPipeline":
        """Create pipeline optimized for building detection."""
        config = PreprocessingConfig.for_building_detection()
        return cls(config=config, target="buildings")


class ConditionalPipeline(PreprocessingPipeline):
    """
    Pipeline that applies steps conditionally based on image analysis.
    
    Analyzes image characteristics (brightness, contrast, etc.) and
    decides which preprocessing steps to apply.
    """
    
    def __init__(self, name: str = "conditional"):
        super().__init__(name=name)
        self._analysis_results: Dict[str, Any] = {}
    
    def analyze_image(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image to determine needed preprocessing."""
        import cv2
        
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate metrics
        mean_brightness = np.mean(gray)
        std_contrast = np.std(gray)
        
        # Histogram analysis
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Check for shadows (bimodal histogram)
        dark_ratio = np.sum(hist[:64])  # Pixels in dark range
        
        # Check for low contrast
        dynamic_range = np.percentile(gray, 99) - np.percentile(gray, 1)
        
        self._analysis_results = {
            "mean_brightness": mean_brightness,
            "contrast_std": std_contrast,
            "dark_ratio": dark_ratio,
            "dynamic_range": dynamic_range,
            "needs_brightness": mean_brightness < 80 or mean_brightness > 200,
            "needs_contrast": std_contrast < 40 or dynamic_range < 150,
            "has_shadows": dark_ratio > 0.25,
            "is_low_contrast": dynamic_range < 100,
        }
        
        return self._analysis_results
    
    def process(
        self,
        image: np.ndarray,
        preserve_original: bool = False
    ) -> PreprocessingResult:
        """Process with conditional step application."""
        
        # Analyze image first
        analysis = self.analyze_image(image)
        
        # Enable/disable steps based on analysis
        for step in self.steps:
            if step.name == "clahe":
                step.enabled = analysis.get("needs_contrast", True)
            elif step.name == "shadow_removal":
                step.enabled = analysis.get("has_shadows", True)
            elif step.name == "gamma":
                step.enabled = analysis.get("needs_brightness", False)
        
        # Run normal pipeline
        result = super().process(image, preserve_original)
        
        # Add analysis to metadata
        result.step_timings["_analysis"] = analysis
        
        return result
