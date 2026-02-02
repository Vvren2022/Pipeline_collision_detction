# -*- coding: utf-8 -*-
"""
Benchmark Runner

Performance benchmarking for detection strategies.
"""

from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
import logging
import time
import json
import statistics
from pathlib import Path
from datetime import datetime
import gc

from ..base import DetectionStrategy, DetectionResult, ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics from a benchmark run."""
    
    # Timing
    inference_times_ms: List[float] = field(default_factory=list)
    total_time_ms: float = 0.0
    
    # Statistics
    mean_time_ms: float = 0.0
    median_time_ms: float = 0.0
    std_time_ms: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    p95_time_ms: float = 0.0
    p99_time_ms: float = 0.0
    
    # Throughput
    images_per_second: float = 0.0
    
    # Memory (if tracked)
    peak_memory_mb: Optional[float] = None
    avg_memory_mb: Optional[float] = None
    
    def compute_statistics(self):
        """Compute statistics from inference times."""
        
        if not self.inference_times_ms:
            return
        
        times = self.inference_times_ms
        
        self.mean_time_ms = statistics.mean(times)
        self.median_time_ms = statistics.median(times)
        self.std_time_ms = statistics.stdev(times) if len(times) > 1 else 0
        self.min_time_ms = min(times)
        self.max_time_ms = max(times)
        
        # Percentiles
        sorted_times = sorted(times)
        n = len(sorted_times)
        self.p95_time_ms = sorted_times[int(0.95 * n)] if n > 0 else 0
        self.p99_time_ms = sorted_times[int(0.99 * n)] if n > 0 else 0
        
        # Throughput
        self.total_time_ms = sum(times)
        if self.total_time_ms > 0:
            self.images_per_second = (len(times) * 1000) / self.total_time_ms
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_images": len(self.inference_times_ms),
            "total_time_ms": self.total_time_ms,
            "mean_time_ms": self.mean_time_ms,
            "median_time_ms": self.median_time_ms,
            "std_time_ms": self.std_time_ms,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "p95_time_ms": self.p95_time_ms,
            "p99_time_ms": self.p99_time_ms,
            "images_per_second": self.images_per_second,
            "peak_memory_mb": self.peak_memory_mb
        }


@dataclass
class BenchmarkResult:
    """Complete benchmark result."""
    
    strategy_name: str
    metrics: PerformanceMetrics
    
    # Test configuration
    num_images: int = 0
    num_warmup: int = 0
    prompts: List[str] = field(default_factory=list)
    
    # Detection stats
    total_detections: int = 0
    avg_detections_per_image: float = 0.0
    
    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    device: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "strategy_name": self.strategy_name,
            "metrics": self.metrics.to_dict(),
            "num_images": self.num_images,
            "num_warmup": self.num_warmup,
            "prompts": self.prompts,
            "total_detections": self.total_detections,
            "avg_detections_per_image": self.avg_detections_per_image,
            "timestamp": self.timestamp.isoformat(),
            "device": self.device,
            "config": self.config
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
    
    def save(self, filepath: str):
        """Save results to file."""
        with open(filepath, "w") as f:
            f.write(self.to_json())
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        return f"""
Benchmark Results: {self.strategy_name}
{'=' * 50}

Performance Metrics:
  Mean Inference:    {self.metrics.mean_time_ms:.1f} ms
  Median Inference:  {self.metrics.median_time_ms:.1f} ms
  Min Inference:     {self.metrics.min_time_ms:.1f} ms
  Max Inference:     {self.metrics.max_time_ms:.1f} ms
  Std Dev:           {self.metrics.std_time_ms:.1f} ms
  P95:               {self.metrics.p95_time_ms:.1f} ms
  P99:               {self.metrics.p99_time_ms:.1f} ms

Throughput:
  Images/Second:     {self.metrics.images_per_second:.2f}
  Total Time:        {self.metrics.total_time_ms / 1000:.2f} s

Detection Stats:
  Total Detections:  {self.total_detections}
  Avg per Image:     {self.avg_detections_per_image:.1f}

Test Configuration:
  Images:            {self.num_images}
  Warmup Runs:       {self.num_warmup}
  Prompts:           {', '.join(self.prompts)}
"""


class BenchmarkRunner:
    """
    Run performance benchmarks on detection strategies.
    
    Usage:
        runner = BenchmarkRunner("samgeo")
        runner.add_images_from_directory("test_images/")
        result = runner.run(prompts=["tree", "building"], warmup_runs=3)
        print(result.summary())
    """
    
    def __init__(
        self,
        strategy_name: str,
        strategy_config: Optional[Dict[str, Any]] = None
    ):
        self.strategy_name = strategy_name
        self.strategy_config = strategy_config or {}
        
        self.image_paths: List[str] = []
        self.registry = ModelRegistry()
        self._strategy: Optional[DetectionStrategy] = None
    
    def add_image(self, image_path: str) -> "BenchmarkRunner":
        """Add a single image. Returns self for chaining."""
        self.image_paths.append(image_path)
        return self
    
    def add_images(self, image_paths: List[str]) -> "BenchmarkRunner":
        """Add multiple images. Returns self for chaining."""
        self.image_paths.extend(image_paths)
        return self
    
    def add_images_from_directory(
        self,
        directory: str,
        extensions: List[str] = [".tif", ".tiff", ".png", ".jpg"]
    ) -> "BenchmarkRunner":
        """Add all images from a directory. Returns self for chaining."""
        
        dir_path = Path(directory)
        if not dir_path.exists():
            raise ValueError(f"Directory not found: {directory}")
        
        for ext in extensions:
            for img_path in dir_path.glob(f"*{ext}"):
                self.image_paths.append(str(img_path))
        
        return self
    
    def _init_strategy(self):
        """Initialize the detection strategy."""
        
        strategy_class = self.registry.get(self.strategy_name)
        if not strategy_class:
            raise ValueError(f"Strategy not found: {self.strategy_name}")
        
        self._strategy = strategy_class(**self.strategy_config)
    
    def run(
        self,
        prompts: List[str],
        warmup_runs: int = 3,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        force_gc: bool = True
    ) -> BenchmarkResult:
        """
        Run the benchmark.
        
        Args:
            prompts: Detection prompts to use
            warmup_runs: Number of warmup runs before timing
            progress_callback: Optional callback(current, total)
            force_gc: Force garbage collection between runs
        
        Returns:
            BenchmarkResult with performance metrics
        """
        
        if not self.image_paths:
            raise ValueError("No images added for benchmarking")
        
        self._init_strategy()
        
        # Warmup runs
        logger.info(f"Running {warmup_runs} warmup iterations...")
        for i in range(warmup_runs):
            for img_path in self.image_paths[:min(3, len(self.image_paths))]:
                try:
                    self._strategy.detect(img_path, prompts)
                except Exception as e:
                    logger.warning(f"Warmup error: {e}")
            
            if force_gc:
                gc.collect()
        
        # Benchmark runs
        logger.info(f"Benchmarking {len(self.image_paths)} images...")
        
        metrics = PerformanceMetrics()
        total_detections = 0
        
        for i, img_path in enumerate(self.image_paths):
            if progress_callback:
                progress_callback(i + 1, len(self.image_paths))
            
            try:
                start_time = time.perf_counter()
                result = self._strategy.detect(img_path, prompts)
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                
                metrics.inference_times_ms.append(elapsed_ms)
                total_detections += len(result.masks)
                
            except Exception as e:
                logger.error(f"Benchmark error on {img_path}: {e}")
            
            if force_gc:
                gc.collect()
        
        # Compute statistics
        metrics.compute_statistics()
        
        avg_detections = (
            total_detections / len(self.image_paths) 
            if self.image_paths else 0
        )
        
        return BenchmarkResult(
            strategy_name=self.strategy_name,
            metrics=metrics,
            num_images=len(self.image_paths),
            num_warmup=warmup_runs,
            prompts=prompts,
            total_detections=total_detections,
            avg_detections_per_image=avg_detections,
            config=self.strategy_config
        )


class ComparativeBenchmark:
    """
    Run comparative benchmarks across multiple strategies.
    
    Usage:
        benchmark = ComparativeBenchmark()
        benchmark.add_strategy("samgeo")
        benchmark.add_strategy("yolo")
        benchmark.add_images_from_directory("test_images/")
        
        results = benchmark.run(prompts=["tree"])
        print(benchmark.comparison_summary(results))
    """
    
    def __init__(self):
        self.strategies: List[tuple[str, Dict[str, Any]]] = []
        self.image_paths: List[str] = []
    
    def add_strategy(
        self,
        name: str,
        config: Optional[Dict[str, Any]] = None
    ) -> "ComparativeBenchmark":
        """Add a strategy to benchmark."""
        self.strategies.append((name, config or {}))
        return self
    
    def add_images_from_directory(
        self,
        directory: str,
        extensions: List[str] = [".tif", ".tiff", ".png", ".jpg"]
    ) -> "ComparativeBenchmark":
        """Add all images from a directory."""
        
        dir_path = Path(directory)
        if not dir_path.exists():
            raise ValueError(f"Directory not found: {directory}")
        
        for ext in extensions:
            for img_path in dir_path.glob(f"*{ext}"):
                self.image_paths.append(str(img_path))
        
        return self
    
    def run(
        self,
        prompts: List[str],
        warmup_runs: int = 3,
        progress_callback: Optional[Callable[[str, int, int], None]] = None
    ) -> Dict[str, BenchmarkResult]:
        """
        Run benchmarks for all strategies.
        
        Returns dict mapping strategy name to results.
        """
        
        results = {}
        
        for strategy_name, strategy_config in self.strategies:
            logger.info(f"Benchmarking strategy: {strategy_name}")
            
            runner = BenchmarkRunner(strategy_name, strategy_config)
            runner.image_paths = self.image_paths.copy()
            
            def wrapped_callback(current, total):
                if progress_callback:
                    progress_callback(strategy_name, current, total)
            
            results[strategy_name] = runner.run(
                prompts=prompts,
                warmup_runs=warmup_runs,
                progress_callback=wrapped_callback
            )
        
        return results
    
    def comparison_summary(
        self, 
        results: Dict[str, BenchmarkResult]
    ) -> str:
        """Generate comparison summary."""
        
        if not results:
            return "No results to compare"
        
        lines = [
            "=" * 70,
            "COMPARATIVE BENCHMARK RESULTS",
            "=" * 70,
            "",
            f"{'Strategy':<20} {'Mean (ms)':<12} {'P95 (ms)':<12} {'Img/s':<10} {'Detections':<12}",
            "-" * 70
        ]
        
        # Sort by mean time
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1].metrics.mean_time_ms
        )
        
        fastest = sorted_results[0] if sorted_results else None
        
        for name, result in sorted_results:
            m = result.metrics
            speedup = ""
            if fastest and name != fastest[0]:
                speedup = f" ({m.mean_time_ms / fastest[1].metrics.mean_time_ms:.1f}x)"
            
            lines.append(
                f"{name:<20} {m.mean_time_ms:<12.1f} {m.p95_time_ms:<12.1f} "
                f"{m.images_per_second:<10.2f} {result.avg_detections_per_image:<12.1f}"
                f"{speedup}"
            )
        
        lines.extend([
            "-" * 70,
            f"\nFastest: {fastest[0] if fastest else 'N/A'}",
            ""
        ])
        
        return "\n".join(lines)
