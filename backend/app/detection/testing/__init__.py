# -*- coding: utf-8 -*-
"""
A/B Testing Framework for Detection Strategies

Compare different detection strategies and configurations.
"""

from .ab_test import (
    ABTestRunner,
    ABTestResult,
    ABTestConfig,
    TestCase,
    MetricType
)
from .comparator import (
    ResultComparator,
    ComparisonReport,
    MetricCalculator
)
from .benchmark import (
    BenchmarkRunner,
    BenchmarkResult,
    PerformanceMetrics,
    ComparativeBenchmark
)
from .ground_truth import (
    GroundTruthLoader,
    AnnotationFormat
)

__all__ = [
    # A/B Testing
    "ABTestRunner",
    "ABTestResult",
    "ABTestConfig",
    "TestCase",
    "MetricType",
    
    # Comparison
    "ResultComparator",
    "ComparisonReport",
    "MetricCalculator",
    
    # Benchmark
    "BenchmarkRunner",
    "BenchmarkResult",
    "PerformanceMetrics",
    "ComparativeBenchmark",
    
    # Ground Truth
    "GroundTruthLoader",
    "AnnotationFormat",
]
