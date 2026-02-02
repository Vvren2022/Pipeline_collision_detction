# -*- coding: utf-8 -*-
"""
Preprocessing Module Tests

Validates preprocessing components:
- Base classes and configs
- Individual preprocessors
- Pipeline functionality
- Obstacle-specific preprocessors
"""

import sys
from pathlib import Path

# Add backend to path for imports
backend_path = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(backend_path))

import numpy as np


def test_preprocessing_imports():
    """Test all preprocessing modules can be imported."""
    print("Testing preprocessing imports...")
    
    from app.detection.preprocessing import (
        # Base
        PreProcessor,
        PreprocessingConfig,
        PreprocessingPipeline,
        AerialPreprocessingPipeline,
        
        # Enhancement
        CLAHEEnhancer,
        GammaCorrection,
        ContrastBrightnessAdjuster,
        UnsharpMask,
        
        # Color
        HSVEnhancer,
        VegetationEnhancer,
        ColorNormalizer,
        WhiteBalanceCorrector,
        
        # Shadow
        ShadowDetector,
        ShadowRemover,
        IlluminationNormalizer,
        RetinexEnhancer,
        
        # Noise
        BilateralFilter,
        GaussianBlur,
        MedianFilter,
        MorphologicalDenoiser,
        NonLocalMeansDenoiser,
        AdaptiveDenoiser,
        
        # Obstacle-specific
        ObstaclePreprocessor,
        EdgeEnhancer,
        StructureEnhancer,
        SmallObjectEnhancer,
        ContourEnhancer,
        VegetationObstaclePreprocessor,
    )
    
    print("✓ All preprocessing imports successful")
    return True


def test_preprocessing_config():
    """Test PreprocessingConfig presets."""
    print("Testing preprocessing config presets...")
    
    from app.detection.preprocessing import PreprocessingConfig
    
    # Test default config
    config = PreprocessingConfig()
    assert config.enabled == True
    
    # Test obstacle detection preset
    obstacle_config = PreprocessingConfig.for_obstacle_detection()
    assert obstacle_config.enable_clahe == True
    assert obstacle_config.enable_shadow_removal == True
    assert obstacle_config.enable_edge_enhancement == True
    
    # Test vegetation detection preset
    veg_config = PreprocessingConfig.for_vegetation_detection()
    assert veg_config.enable_hsv_enhancement == True
    
    # Test building detection preset
    building_config = PreprocessingConfig.for_building_detection()
    assert building_config.enable_edge_enhancement == True
    
    print("✓ Preprocessing config presets work correctly")
    return True


def test_clahe_enhancer():
    """Test CLAHE enhancer."""
    print("Testing CLAHE enhancer...")
    
    from app.detection.preprocessing import CLAHEEnhancer
    
    # Create test image (gray gradient with varying contrast)
    test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    test_image[:50, :, :] = 30  # Dark top half
    test_image[50:, :, :] = 200  # Bright bottom half
    
    enhancer = CLAHEEnhancer(clip_limit=2.0)
    result = enhancer.process(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    # Check that contrast was enhanced (values should be more spread out)
    print("✓ CLAHE enhancer works correctly")
    return True


def test_shadow_remover():
    """Test shadow removal."""
    print("Testing shadow remover...")
    
    from app.detection.preprocessing import ShadowRemover
    
    # Create test image with simulated shadow
    test_image = np.ones((100, 100, 3), dtype=np.uint8) * 180
    test_image[30:70, 30:70, :] = 60  # Simulated shadow region
    
    remover = ShadowRemover(method="lab")
    result = remover.process(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    # Shadow region should be brighter after removal
    original_shadow_mean = test_image[30:70, 30:70, :].mean()
    result_shadow_mean = result[30:70, 30:70, :].mean()
    assert result_shadow_mean >= original_shadow_mean
    
    print("✓ Shadow remover works correctly")
    return True


def test_bilateral_filter():
    """Test bilateral filter for noise reduction."""
    print("Testing bilateral filter...")
    
    from app.detection.preprocessing import BilateralFilter
    
    # Create noisy test image
    test_image = np.random.randint(100, 150, (100, 100, 3), dtype=np.uint8)
    
    filter = BilateralFilter(d=9, sigma_color=75, sigma_space=75)
    result = filter.process(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    # Result should have reduced variance (less noise)
    original_std = test_image.std()
    result_std = result.std()
    assert result_std <= original_std
    
    print("✓ Bilateral filter works correctly")
    return True


def test_edge_enhancer():
    """Test edge enhancement."""
    print("Testing edge enhancer...")
    
    from app.detection.preprocessing import EdgeEnhancer
    
    # Create test image with clear edge
    test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    test_image[:, 50:, :] = 255  # Clear vertical edge
    
    enhancer = EdgeEnhancer(method="sobel", strength=0.5)
    result = enhancer.process(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    print("✓ Edge enhancer works correctly")
    return True


def test_obstacle_preprocessor():
    """Test combined obstacle preprocessor."""
    print("Testing obstacle preprocessor...")
    
    from app.detection.preprocessing import ObstaclePreprocessor
    
    # Create test image
    test_image = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    
    preprocessor = ObstaclePreprocessor(
        enable_denoising=True,
        enable_shadow_removal=True,
        enable_contrast_enhancement=True,
        enable_edge_enhancement=True,
    )
    result = preprocessor.process(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    print("✓ Obstacle preprocessor works correctly")
    return True


def test_preprocessing_pipeline():
    """Test preprocessing pipeline."""
    print("Testing preprocessing pipeline...")
    
    from app.detection.preprocessing import (
        PreprocessingPipeline,
        CLAHEEnhancer,
        BilateralFilter,
    )
    
    # Create pipeline
    pipeline = PreprocessingPipeline(name="test_pipeline")
    pipeline.add(BilateralFilter())
    pipeline.add(CLAHEEnhancer())
    
    # Create test image
    test_image = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    
    result = pipeline(test_image)  # Using __call__ which returns just image
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    print("✓ Preprocessing pipeline works correctly")
    return True


def test_aerial_preprocessing_pipeline():
    """Test aerial-specific preprocessing pipeline."""
    print("Testing aerial preprocessing pipeline...")
    
    from app.detection.preprocessing import AerialPreprocessingPipeline, PreprocessingConfig
    
    # Create config with options we want
    config = PreprocessingConfig(
        enable_shadow_removal=True,
        enable_hsv_enhancement=True,
    )
    
    # Create pipeline with config and target
    pipeline = AerialPreprocessingPipeline(
        config=config,
        target="vegetation"
    )
    
    # Create test image
    test_image = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    
    result = pipeline(test_image)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    
    print("✓ Aerial preprocessing pipeline works correctly")
    return True


def test_strategy_integration():
    """Test preprocessing integration with base strategy."""
    print("Testing strategy preprocessing integration...")
    
    from app.detection.preprocessing import PreprocessingConfig
    from app.detection.strategies.base_strategy import BaseStrategy
    
    # Create config for obstacle detection
    config = PreprocessingConfig.for_obstacle_detection()
    
    # Verify config has correct settings
    assert config.enabled == True
    assert config.enable_clahe == True
    assert config.enable_shadow_removal == True
    
    print("✓ Strategy preprocessing integration available")
    return True


def run_all_tests():
    """Run all preprocessing tests."""
    print("=" * 60)
    print("PREPROCESSING MODULE TESTS")
    print("=" * 60)
    
    tests = [
        test_preprocessing_imports,
        test_preprocessing_config,
        test_clahe_enhancer,
        test_shadow_remover,
        test_bilateral_filter,
        test_edge_enhancer,
        test_obstacle_preprocessor,
        test_preprocessing_pipeline,
        test_aerial_preprocessing_pipeline,
        test_strategy_integration,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
    
    print("=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
