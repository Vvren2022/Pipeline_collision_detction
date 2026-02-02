# -*- coding: utf-8 -*-
"""
Detection Module Test Script

Quick validation script for testing the detection module implementation.
Run this to verify all components are working correctly.

Usage:
    python -m backend.app.detection.test_detection
    
    or from project root:
    python backend/app/detection/test_detection.py
"""

import sys
import os
from pathlib import Path
from typing import Optional
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all modules can be imported."""
    print("\n" + "=" * 60)
    print("TEST: Module Imports")
    print("=" * 60)
    
    imports_ok = True
    
    # Core imports
    try:
        from backend.app.detection import (
            DetectionStrategy,
            DetectionResult,
            ModelRegistry,
            BoundingBox,
            DetectionMask,
            DetectionConfig,
            FeatureFlags,
        )
        print("✓ Core detection module imports OK")
    except ImportError as e:
        print(f"✗ Core imports failed: {e}")
        imports_ok = False
    
    # Config imports
    try:
        from backend.app.detection.config import (
            DetectionConfig,
            SAMGeoConfig,
            YOLOConfig,
            FeatureFlags,
            TREE_THRESHOLDS,
        )
        print("✓ Config module imports OK")
    except ImportError as e:
        print(f"✗ Config imports failed: {e}")
        imports_ok = False
    
    # Strategy imports
    try:
        from backend.app.detection.strategies import (
            BaseStrategy,
            SAMGeoStrategy,
            YOLOStrategy,
            LangSAMStrategy,
            SAHIStrategy,
            EnsembleStrategy,
            register_all_strategies,
        )
        print("✓ Strategy module imports OK")
    except ImportError as e:
        print(f"✗ Strategy imports failed: {e}")
        imports_ok = False
    
    # Post-processing imports
    try:
        from backend.app.detection.postprocessing import (
            PostProcessor,
            ConfidenceFilter,
            NMSProcessor,
            MorphologyProcessor,
            ShapeRefinementProcessor,
            PostProcessingPipeline,
            EnhancedPostProcessor,
        )
        print("✓ Post-processing module imports OK")
    except ImportError as e:
        print(f"✗ Post-processing imports failed: {e}")
        imports_ok = False
    
    # Testing imports
    try:
        from backend.app.detection.testing import (
            ABTestRunner,
            ABTestConfig,
            TestCase,
            ResultComparator,
            BenchmarkRunner,
            GroundTruthLoader,
        )
        print("✓ Testing module imports OK")
    except ImportError as e:
        print(f"✗ Testing imports failed: {e}")
        imports_ok = False
    
    return imports_ok


def test_registry():
    """Test model registry functionality."""
    print("\n" + "=" * 60)
    print("TEST: Model Registry")
    print("=" * 60)
    
    try:
        from backend.app.detection import ModelRegistry
        from backend.app.detection.strategies import register_all_strategies
        
        # Register strategies
        register_all_strategies()
        
        registry = ModelRegistry()
        strategies = registry.list_strategies()
        
        print(f"Registered strategies: {strategies}")
        
        # Test getting each strategy
        for name in strategies:
            strategy_class = registry.get(name)
            if strategy_class:
                print(f"✓ Strategy '{name}' registered correctly")
            else:
                print(f"✗ Strategy '{name}' not found")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ Registry test failed: {e}")
        return False


def test_config():
    """Test configuration classes."""
    print("\n" + "=" * 60)
    print("TEST: Configuration")
    print("=" * 60)
    
    try:
        from backend.app.detection.config import (
            DetectionConfig,
            SAMGeoConfig,
            FeatureFlags,
            TREE_THRESHOLDS,
        )
        
        # Test default config
        config = DetectionConfig()
        print(f"Default strategy: {config.default_strategy}")
        print(f"Confidence threshold: {config.confidence_threshold}")
        print(f"NMS threshold: {config.nms_threshold}")
        
        # Test SAMGeo config
        samgeo_config = SAMGeoConfig()
        print(f"SAMGeo model: {samgeo_config.model_type}")
        
        # Test feature flags
        flags = FeatureFlags()
        print(f"Use enhanced pipeline: {flags.use_enhanced_pipeline}")
        print(f"Enable A/B testing: {flags.enable_ab_testing}")
        
        # Test thresholds
        print(f"Tree confidence threshold: {TREE_THRESHOLDS.confidence_threshold}")
        
        print("✓ Configuration tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Config test failed: {e}")
        return False


def test_postprocessing():
    """Test post-processing pipeline."""
    print("\n" + "=" * 60)
    print("TEST: Post-Processing Pipeline")
    print("=" * 60)
    
    try:
        from backend.app.detection.postprocessing import (
            PostProcessingPipeline,
            ConfidenceFilter,
            AreaFilter,
            NMSProcessor,
            EnhancedPostProcessor,
        )
        
        # Create pipeline
        pipeline = PostProcessingPipeline()
        pipeline.add(ConfidenceFilter(min_confidence=0.35))
        pipeline.add(AreaFilter(min_area=50))
        pipeline.add(NMSProcessor(iou_threshold=0.45))
        
        print(f"Pipeline has {len(pipeline.processors)} processors")
        
        # Test enhanced processor
        processor = EnhancedPostProcessor.for_trees()
        print(f"Tree processor config: confidence={processor.config['confidence_threshold']}")
        
        processor = EnhancedPostProcessor.for_buildings()
        print(f"Building processor config: confidence={processor.config['confidence_threshold']}")
        
        print("✓ Post-processing tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Post-processing test failed: {e}")
        return False


def test_ab_testing():
    """Test A/B testing framework."""
    print("\n" + "=" * 60)
    print("TEST: A/B Testing Framework")
    print("=" * 60)
    
    try:
        from backend.app.detection.testing import (
            ABTestRunner,
            ABTestConfig,
            TestCase,
            MetricType,
        )
        
        # Create config
        config = ABTestConfig(
            name="Test: SAMGeo vs YOLO",
            description="Quick validation test",
            strategy_a="samgeo",
            strategy_b="yolo",
            prompts=["tree", "building"]
        )
        
        print(f"Test name: {config.name}")
        print(f"Strategy A: {config.strategy_a}")
        print(f"Strategy B: {config.strategy_b}")
        print(f"Metrics: {[m.value for m in config.metrics]}")
        
        # Create runner (don't run without actual images)
        runner = ABTestRunner(config)
        
        # Add dummy test case
        test_case = TestCase(
            image_path="dummy_image.tif",
            name="test_image_1",
            prompts=["tree"]
        )
        
        runner.add_test_case(test_case)
        print(f"Test cases added: {len(runner.test_cases)}")
        
        print("✓ A/B testing framework tests passed")
        return True
        
    except Exception as e:
        print(f"✗ A/B testing test failed: {e}")
        return False


def test_benchmark():
    """Test benchmark runner."""
    print("\n" + "=" * 60)
    print("TEST: Benchmark Runner")
    print("=" * 60)
    
    try:
        from backend.app.detection.testing import (
            BenchmarkRunner,
            PerformanceMetrics,
            ComparativeBenchmark,
        )
        
        # Test performance metrics
        metrics = PerformanceMetrics()
        metrics.inference_times_ms = [100, 120, 95, 110, 105]
        metrics.compute_statistics()
        
        print(f"Mean time: {metrics.mean_time_ms:.1f} ms")
        print(f"Median time: {metrics.median_time_ms:.1f} ms")
        print(f"P95 time: {metrics.p95_time_ms:.1f} ms")
        
        # Create benchmark runner
        runner = BenchmarkRunner("samgeo")
        print(f"Benchmark runner created for strategy: {runner.strategy_name}")
        
        # Create comparative benchmark
        comparative = ComparativeBenchmark()
        comparative.add_strategy("samgeo")
        comparative.add_strategy("yolo")
        print(f"Comparative benchmark has {len(comparative.strategies)} strategies")
        
        print("✓ Benchmark tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Benchmark test failed: {e}")
        return False


def test_detection_result():
    """Test detection result dataclass."""
    print("\n" + "=" * 60)
    print("TEST: Detection Result")
    print("=" * 60)
    
    try:
        import numpy as np
        from backend.app.detection import DetectionResult, DetectionMask, BoundingBox
        
        # Create mock mask
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[25:75, 25:75] = 1
        
        detection_mask = DetectionMask(
            mask=mask,
            confidence=0.85,
            label="tree",
            area_pixels=2500
        )
        
        # Create bounding box (uses x1, y1, x2, y2 format)
        bbox = BoundingBox(
            x1=25, y1=25, x2=75, y2=75,
            confidence=0.85,
            label="tree"
        )
        
        # Create result
        result = DetectionResult(
            masks=[detection_mask],
            boxes=[bbox],
            strategy_name="test_strategy",
            prompts_used=["tree"],
            inference_time_ms=150.5,
            image_width=100,
            image_height=100
        )
        
        print(f"Masks: {len(result.masks)}")
        print(f"Boxes: {len(result.boxes)}")
        print(f"Strategy: {result.strategy_name}")
        print(f"Inference time: {result.inference_time_ms} ms")
        
        print("✓ Detection result tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Detection result test failed: {e}")
        return False


def run_all_tests():
    """Run all validation tests."""
    print("\n" + "=" * 60)
    print("DETECTION MODULE VALIDATION TESTS")
    print("=" * 60)
    
    results = {
        "imports": test_imports(),
        "registry": test_registry(),
        "config": test_config(),
        "postprocessing": test_postprocessing(),
        "ab_testing": test_ab_testing(),
        "benchmark": test_benchmark(),
        "detection_result": test_detection_result(),
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {test_name}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Detection module is ready.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please check the output above.")
        return 1


if __name__ == "__main__":
    # Add project root to path
    project_root = Path(__file__).parent.parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    exit_code = run_all_tests()
    sys.exit(exit_code)
