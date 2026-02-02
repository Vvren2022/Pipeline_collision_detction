# -*- coding: utf-8 -*-
"""
A/B Test Runner

Run controlled experiments comparing detection strategies.
"""

from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import logging
import time
import json
from pathlib import Path
from datetime import datetime

from ..base import DetectionStrategy, DetectionResult, ModelRegistry

logger = logging.getLogger(__name__)


class MetricType(Enum):
    """Types of metrics to compute."""
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    IOU = "iou"
    INFERENCE_TIME = "inference_time"
    DETECTION_COUNT = "detection_count"
    FALSE_POSITIVE_RATE = "false_positive_rate"
    FALSE_NEGATIVE_RATE = "false_negative_rate"


@dataclass
class TestCase:
    """Single test case with input image and optional ground truth."""
    
    image_path: str
    name: str = ""
    ground_truth_path: Optional[str] = None
    prompts: Optional[List[str]] = None
    expected_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.name:
            self.name = Path(self.image_path).stem


@dataclass
class ABTestConfig:
    """Configuration for A/B test."""
    
    name: str
    description: str = ""
    
    # Strategies to compare
    strategy_a: str = "samgeo"
    strategy_b: str = "yolo"
    
    # Strategy-specific configs
    strategy_a_config: Dict[str, Any] = field(default_factory=dict)
    strategy_b_config: Dict[str, Any] = field(default_factory=dict)
    
    # Test settings
    metrics: List[MetricType] = field(default_factory=lambda: [
        MetricType.PRECISION,
        MetricType.RECALL,
        MetricType.F1_SCORE,
        MetricType.INFERENCE_TIME
    ])
    
    # Prompts to use
    prompts: List[str] = field(default_factory=lambda: [
        "tree", "building", "vehicle", "obstacle"
    ])
    
    # Thresholds
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    
    # Output
    output_dir: Optional[str] = None
    save_visualizations: bool = True


@dataclass
class ABTestResult:
    """Results from A/B test comparison."""
    
    config: ABTestConfig
    
    # Per-strategy results
    results_a: List[DetectionResult] = field(default_factory=list)
    results_b: List[DetectionResult] = field(default_factory=list)
    
    # Aggregated metrics
    metrics_a: Dict[str, float] = field(default_factory=dict)
    metrics_b: Dict[str, float] = field(default_factory=dict)
    
    # Per-test-case metrics
    per_case_metrics: List[Dict[str, Any]] = field(default_factory=list)
    
    # Summary
    winner: Optional[str] = None
    summary: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "config": {
                "name": self.config.name,
                "description": self.config.description,
                "strategy_a": self.config.strategy_a,
                "strategy_b": self.config.strategy_b,
                "prompts": self.config.prompts,
                "confidence_threshold": self.config.confidence_threshold
            },
            "metrics_a": self.metrics_a,
            "metrics_b": self.metrics_b,
            "per_case_metrics": self.per_case_metrics,
            "winner": self.winner,
            "summary": self.summary,
            "timestamp": self.timestamp.isoformat()
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
    
    def save(self, filepath: str):
        """Save results to file."""
        with open(filepath, "w") as f:
            f.write(self.to_json())


class ABTestRunner:
    """
    Run A/B tests comparing detection strategies.
    
    Usage:
        config = ABTestConfig(
            name="SAMGeo vs YOLO",
            strategy_a="samgeo",
            strategy_b="yolo"
        )
        
        runner = ABTestRunner(config)
        runner.add_test_case(TestCase(image_path="test1.tif"))
        runner.add_test_case(TestCase(image_path="test2.tif"))
        
        results = runner.run()
        print(results.summary)
    """
    
    def __init__(self, config: ABTestConfig):
        self.config = config
        self.test_cases: List[TestCase] = []
        self.registry = ModelRegistry()
        
        # Get strategies
        self.strategy_a: Optional[DetectionStrategy] = None
        self.strategy_b: Optional[DetectionStrategy] = None
        
    def add_test_case(self, test_case: TestCase) -> "ABTestRunner":
        """Add a test case. Returns self for chaining."""
        self.test_cases.append(test_case)
        return self
    
    def add_test_cases_from_directory(
        self, 
        directory: str,
        extensions: List[str] = [".tif", ".tiff", ".png", ".jpg"]
    ) -> "ABTestRunner":
        """Add all images from a directory as test cases."""
        
        dir_path = Path(directory)
        if not dir_path.exists():
            raise ValueError(f"Directory not found: {directory}")
        
        for ext in extensions:
            for img_path in dir_path.glob(f"*{ext}"):
                self.add_test_case(TestCase(
                    image_path=str(img_path),
                    name=img_path.stem
                ))
        
        return self
    
    def _init_strategies(self):
        """Initialize detection strategies."""
        
        # Strategy A
        strategy_a_class = self.registry.get(self.config.strategy_a)
        if strategy_a_class:
            self.strategy_a = strategy_a_class(**self.config.strategy_a_config)
        else:
            raise ValueError(f"Strategy not found: {self.config.strategy_a}")
        
        # Strategy B
        strategy_b_class = self.registry.get(self.config.strategy_b)
        if strategy_b_class:
            self.strategy_b = strategy_b_class(**self.config.strategy_b_config)
        else:
            raise ValueError(f"Strategy not found: {self.config.strategy_b}")
    
    def run(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> ABTestResult:
        """
        Run the A/B test.
        
        Args:
            progress_callback: Optional callback(current, total, message)
        
        Returns:
            ABTestResult with comparison metrics
        """
        
        if not self.test_cases:
            raise ValueError("No test cases added")
        
        self._init_strategies()
        
        results_a: List[DetectionResult] = []
        results_b: List[DetectionResult] = []
        per_case_metrics: List[Dict[str, Any]] = []
        
        total = len(self.test_cases)
        
        for i, test_case in enumerate(self.test_cases):
            if progress_callback:
                progress_callback(i + 1, total, f"Testing: {test_case.name}")
            
            logger.info(f"Running test case {i + 1}/{total}: {test_case.name}")
            
            prompts = test_case.prompts or self.config.prompts
            
            # Run Strategy A
            try:
                result_a = self.strategy_a.detect(
                    test_case.image_path,
                    prompts
                )
                results_a.append(result_a)
            except Exception as e:
                logger.error(f"Strategy A failed on {test_case.name}: {e}")
                result_a = None
            
            # Run Strategy B
            try:
                result_b = self.strategy_b.detect(
                    test_case.image_path,
                    prompts
                )
                results_b.append(result_b)
            except Exception as e:
                logger.error(f"Strategy B failed on {test_case.name}: {e}")
                result_b = None
            
            # Compute per-case metrics
            case_metrics = self._compute_case_metrics(
                test_case, result_a, result_b
            )
            per_case_metrics.append(case_metrics)
        
        # Aggregate metrics
        metrics_a = self._aggregate_metrics(results_a)
        metrics_b = self._aggregate_metrics(results_b)
        
        # Determine winner
        winner, summary = self._determine_winner(metrics_a, metrics_b)
        
        return ABTestResult(
            config=self.config,
            results_a=results_a,
            results_b=results_b,
            metrics_a=metrics_a,
            metrics_b=metrics_b,
            per_case_metrics=per_case_metrics,
            winner=winner,
            summary=summary
        )
    
    def _compute_case_metrics(
        self,
        test_case: TestCase,
        result_a: Optional[DetectionResult],
        result_b: Optional[DetectionResult]
    ) -> Dict[str, Any]:
        """Compute metrics for a single test case."""
        
        metrics = {
            "test_case": test_case.name,
            "strategy_a": {
                "detection_count": len(result_a.masks) if result_a else 0,
                "inference_time_ms": result_a.inference_time_ms if result_a else None,
                "error": None if result_a else "Failed"
            },
            "strategy_b": {
                "detection_count": len(result_b.masks) if result_b else 0,
                "inference_time_ms": result_b.inference_time_ms if result_b else None,
                "error": None if result_b else "Failed"
            }
        }
        
        # Add ground truth comparison if available
        if test_case.ground_truth_path and result_a and result_b:
            # This would load ground truth and compute precision/recall
            pass
        
        return metrics
    
    def _aggregate_metrics(
        self, 
        results: List[DetectionResult]
    ) -> Dict[str, float]:
        """Aggregate metrics across all test cases."""
        
        if not results:
            return {}
        
        total_detections = sum(len(r.masks) for r in results)
        total_time = sum(r.inference_time_ms for r in results)
        avg_time = total_time / len(results) if results else 0
        avg_detections = total_detections / len(results) if results else 0
        
        # Confidence statistics
        all_confidences = []
        for r in results:
            all_confidences.extend([m.confidence for m in r.masks])
        
        avg_confidence = (
            sum(all_confidences) / len(all_confidences) 
            if all_confidences else 0
        )
        
        return {
            "total_test_cases": len(results),
            "total_detections": total_detections,
            "avg_detections_per_image": avg_detections,
            "total_inference_time_ms": total_time,
            "avg_inference_time_ms": avg_time,
            "avg_confidence": avg_confidence
        }
    
    def _determine_winner(
        self,
        metrics_a: Dict[str, float],
        metrics_b: Dict[str, float]
    ) -> tuple[Optional[str], str]:
        """Determine the winning strategy and generate summary."""
        
        if not metrics_a or not metrics_b:
            return None, "Insufficient results for comparison"
        
        scores = {
            "a": 0,
            "b": 0
        }
        
        comparisons = []
        
        # Compare inference time (lower is better)
        time_a = metrics_a.get("avg_inference_time_ms", float("inf"))
        time_b = metrics_b.get("avg_inference_time_ms", float("inf"))
        
        if time_a < time_b:
            scores["a"] += 1
            comparisons.append(f"Strategy A is faster ({time_a:.1f}ms vs {time_b:.1f}ms)")
        else:
            scores["b"] += 1
            comparisons.append(f"Strategy B is faster ({time_b:.1f}ms vs {time_a:.1f}ms)")
        
        # Compare confidence (higher is better)
        conf_a = metrics_a.get("avg_confidence", 0)
        conf_b = metrics_b.get("avg_confidence", 0)
        
        if conf_a > conf_b:
            scores["a"] += 1
            comparisons.append(f"Strategy A has higher confidence ({conf_a:.3f} vs {conf_b:.3f})")
        else:
            scores["b"] += 1
            comparisons.append(f"Strategy B has higher confidence ({conf_b:.3f} vs {conf_a:.3f})")
        
        # Determine winner
        if scores["a"] > scores["b"]:
            winner = self.config.strategy_a
        elif scores["b"] > scores["a"]:
            winner = self.config.strategy_b
        else:
            winner = "tie"
        
        summary = f"A/B Test Results: {self.config.name}\n"
        summary += f"Winner: {winner}\n\n"
        summary += "Comparisons:\n"
        summary += "\n".join(f"  - {c}" for c in comparisons)
        summary += f"\n\nStrategy A ({self.config.strategy_a}):\n"
        summary += f"  - Avg inference: {metrics_a.get('avg_inference_time_ms', 0):.1f}ms\n"
        summary += f"  - Avg detections: {metrics_a.get('avg_detections_per_image', 0):.1f}\n"
        summary += f"  - Avg confidence: {metrics_a.get('avg_confidence', 0):.3f}\n"
        summary += f"\nStrategy B ({self.config.strategy_b}):\n"
        summary += f"  - Avg inference: {metrics_b.get('avg_inference_time_ms', 0):.1f}ms\n"
        summary += f"  - Avg detections: {metrics_b.get('avg_detections_per_image', 0):.1f}\n"
        summary += f"  - Avg confidence: {metrics_b.get('avg_confidence', 0):.3f}\n"
        
        return winner, summary


class QuickABTest:
    """
    Quick A/B test helper for single-image comparisons.
    
    Usage:
        test = QuickABTest("samgeo", "yolo")
        result = test.compare("image.tif", ["tree", "building"])
        print(result)
    """
    
    def __init__(
        self,
        strategy_a: str,
        strategy_b: str,
        strategy_a_config: Optional[Dict[str, Any]] = None,
        strategy_b_config: Optional[Dict[str, Any]] = None
    ):
        self.config = ABTestConfig(
            name=f"Quick: {strategy_a} vs {strategy_b}",
            strategy_a=strategy_a,
            strategy_b=strategy_b,
            strategy_a_config=strategy_a_config or {},
            strategy_b_config=strategy_b_config or {}
        )
        self.runner = ABTestRunner(self.config)
    
    def compare(
        self,
        image_path: str,
        prompts: List[str]
    ) -> ABTestResult:
        """Run quick comparison on a single image."""
        
        self.runner.add_test_case(TestCase(
            image_path=image_path,
            prompts=prompts
        ))
        
        return self.runner.run()
