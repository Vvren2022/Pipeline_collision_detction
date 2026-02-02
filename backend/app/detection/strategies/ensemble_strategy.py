# -*- coding: utf-8 -*-
"""
Ensemble Detection Strategy

Combines multiple detection strategies with configurable fusion methods.
"""

import logging
from typing import List, Dict, Any, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from .base_strategy import BaseStrategy
from ..base import DetectionStrategy, DetectionResult, DetectionMask, BoundingBox, ModelRegistry
from ..config import EnsembleConfig, get_model_config

logger = logging.getLogger(__name__)


class EnsembleStrategy(BaseStrategy):
    """
    Ensemble detection strategy combining multiple models.
    
    Provides highest accuracy by combining strengths of different
    detection approaches (e.g., SAMGeo + YOLO).
    
    Fusion methods:
    - weighted_nms: Weight by confidence, then NMS
    - union: Keep all detections from all models
    - intersection: Keep only detections agreed by multiple models
    - voting: Keep detections with minimum vote count
    
    Usage:
        ensemble = EnsembleStrategy(
            strategies=["samgeo", "yolo"],
            weights=[0.6, 0.4]
        )
        result = ensemble.detect("image.tif", prompts=["tree"])
    """
    
    def __init__(
        self,
        config: Optional[EnsembleConfig] = None,
        strategies: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        **kwargs
    ):
        super().__init__(name="ensemble", config=kwargs)
        
        # Use provided params or config
        self.ensemble_config = config or get_model_config("ensemble")
        
        if strategies:
            self.ensemble_config.strategies = strategies
        if weights:
            self.ensemble_config.weights = weights
        
        # Validate
        self.ensemble_config.validate()
        
        self._strategies: Dict[str, DetectionStrategy] = {}
        self._registry = None
    
    def load_model(self) -> None:
        """Load all strategies in the ensemble."""
        logger.info(f"Loading ensemble strategies: {self.ensemble_config.strategies}")
        
        # Get registry
        self._registry = ModelRegistry()
        
        # Load each strategy
        for strategy_name in self.ensemble_config.strategies:
            try:
                if strategy_name in self._registry:
                    strategy = self._registry.get(strategy_name)
                else:
                    # Create strategy if not registered
                    strategy = self._create_strategy(strategy_name)
                    self._registry.register(strategy_name, strategy)
                
                strategy.ensure_loaded()
                self._strategies[strategy_name] = strategy
                logger.info(f"  Loaded: {strategy_name}")
                
            except Exception as e:
                logger.error(f"  Failed to load {strategy_name}: {e}")
        
        if len(self._strategies) == 0:
            raise RuntimeError("No strategies could be loaded for ensemble")
        
        self._is_loaded = True
        logger.info(f"Ensemble ready with {len(self._strategies)} strategies")
    
    def _create_strategy(self, name: str) -> DetectionStrategy:
        """Create a strategy instance by name."""
        if name == "samgeo":
            from .samgeo_strategy import SAMGeoStrategy
            return SAMGeoStrategy()
        elif name == "yolo":
            from .yolo_strategy import YOLOStrategy
            return YOLOStrategy()
        elif name == "langsam":
            from .langsam_strategy import LangSAMStrategy
            return LangSAMStrategy()
        elif name == "sahi":
            from .sahi_strategy import SAHIStrategy
            return SAHIStrategy()
        else:
            raise ValueError(f"Unknown strategy: {name}")
    
    def unload_model(self) -> None:
        """Unload all strategies."""
        for name, strategy in self._strategies.items():
            strategy.unload_model()
        self._strategies.clear()
        self._is_loaded = False
        logger.info("Ensemble strategies unloaded")
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Run ensemble detection.
        
        Executes all strategies and fuses results.
        """
        # Run detection with each strategy
        if self.ensemble_config.parallel_inference:
            results = self._run_parallel(image, prompts, thresholds, **kwargs)
        else:
            results = self._run_sequential(image, prompts, thresholds, **kwargs)
        
        # Fuse results
        fused_result = self._fuse_results(results, thresholds)
        
        # Add ensemble metadata
        fused_result.metadata["ensemble"] = {
            "strategies": list(self._strategies.keys()),
            "weights": self.ensemble_config.weights,
            "fusion_method": self.ensemble_config.fusion_method,
            "individual_counts": {
                name: r.num_detections for name, r in results.items()
            }
        }
        
        return fused_result
    
    def _run_parallel(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> Dict[str, DetectionResult]:
        """Run strategies in parallel."""
        results = {}
        
        with ThreadPoolExecutor(max_workers=len(self._strategies)) as executor:
            futures = {
                executor.submit(
                    self._run_single_strategy,
                    name, strategy, image, prompts, thresholds, kwargs
                ): name
                for name, strategy in self._strategies.items()
            }
            
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as e:
                    logger.error(f"Strategy {name} failed: {e}")
        
        return results
    
    def _run_sequential(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> Dict[str, DetectionResult]:
        """Run strategies sequentially."""
        results = {}
        
        for name, strategy in self._strategies.items():
            try:
                result = self._run_single_strategy(
                    name, strategy, image, prompts, thresholds, kwargs
                )
                results[name] = result
            except Exception as e:
                logger.error(f"Strategy {name} failed: {e}")
        
        return results
    
    def _run_single_strategy(
        self,
        name: str,
        strategy: DetectionStrategy,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        kwargs: Dict[str, Any]
    ) -> DetectionResult:
        """Run a single strategy and return result."""
        logger.debug(f"Running {name}...")
        
        result = strategy._detect_impl(image, prompts, thresholds, **kwargs)
        result.strategy_name = name
        
        logger.debug(f"  {name}: {result.num_detections} detections")
        return result
    
    def _fuse_results(
        self,
        results: Dict[str, DetectionResult],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """
        Fuse results from multiple strategies.
        
        Args:
            results: Dict of strategy_name -> DetectionResult
            thresholds: Threshold configuration
            
        Returns:
            Fused DetectionResult
        """
        method = self.ensemble_config.fusion_method
        
        if method == "weighted_nms":
            return self._fuse_weighted_nms(results, thresholds)
        elif method == "union":
            return self._fuse_union(results)
        elif method == "intersection":
            return self._fuse_intersection(results, thresholds)
        elif method == "voting":
            return self._fuse_voting(results, thresholds)
        else:
            logger.warning(f"Unknown fusion method: {method}, using union")
            return self._fuse_union(results)
    
    def _fuse_weighted_nms(
        self,
        results: Dict[str, DetectionResult],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """Fuse with weighted confidences, then apply NMS."""
        all_boxes = []
        all_masks = []
        
        # Collect all detections with weighted confidence
        for i, (name, result) in enumerate(results.items()):
            weight = self.ensemble_config.weights[i] if i < len(self.ensemble_config.weights) else 1.0
            
            for box in result.boxes:
                weighted_box = BoundingBox(
                    x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2,
                    confidence=box.confidence * weight,
                    label=box.label
                )
                all_boxes.append(weighted_box)
            
            for mask in result.masks:
                weighted_mask = DetectionMask(
                    mask=mask.mask,
                    confidence=mask.confidence * weight,
                    label=mask.label,
                    area_pixels=mask.area_pixels
                )
                all_masks.append(weighted_mask)
        
        # Apply NMS
        nms_boxes = self._apply_nms_boxes(all_boxes, thresholds["nms_threshold"])
        nms_masks = self._apply_nms_masks(all_masks, thresholds["nms_threshold"])
        
        return DetectionResult(
            masks=nms_masks,
            boxes=nms_boxes
        )
    
    def _fuse_union(self, results: Dict[str, DetectionResult]) -> DetectionResult:
        """Keep all detections from all strategies."""
        all_boxes = []
        all_masks = []
        
        for result in results.values():
            all_boxes.extend(result.boxes)
            all_masks.extend(result.masks)
        
        return DetectionResult(masks=all_masks, boxes=all_boxes)
    
    def _fuse_intersection(
        self,
        results: Dict[str, DetectionResult],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """Keep only detections that appear in multiple strategies."""
        if len(results) < 2:
            return self._fuse_union(results)
        
        # Get boxes from first result
        result_list = list(results.values())
        base_boxes = result_list[0].boxes
        
        # Find matching boxes in other results
        matched_boxes = []
        for base_box in base_boxes:
            votes = 1
            for other_result in result_list[1:]:
                if self._has_matching_box(base_box, other_result.boxes, thresholds["nms_threshold"]):
                    votes += 1
            
            if votes >= self.ensemble_config.min_votes:
                matched_boxes.append(base_box)
        
        return DetectionResult(boxes=matched_boxes, masks=[])
    
    def _fuse_voting(
        self,
        results: Dict[str, DetectionResult],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """Use voting mechanism - keep detections with minimum votes."""
        all_boxes = []
        
        for result in results.values():
            all_boxes.extend(result.boxes)
        
        # Group similar boxes and count votes
        groups = self._group_similar_boxes(all_boxes, thresholds["nms_threshold"])
        
        voted_boxes = []
        for group in groups:
            if len(group) >= self.ensemble_config.min_votes:
                # Keep box with highest confidence
                best_box = max(group, key=lambda b: b.confidence)
                voted_boxes.append(best_box)
        
        return DetectionResult(boxes=voted_boxes, masks=[])
    
    def _apply_nms_boxes(
        self,
        boxes: List[BoundingBox],
        iou_threshold: float
    ) -> List[BoundingBox]:
        """Apply Non-Maximum Suppression to boxes."""
        if not boxes:
            return []
        
        # Sort by confidence
        sorted_boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        
        kept = []
        while sorted_boxes:
            best = sorted_boxes.pop(0)
            kept.append(best)
            
            # Remove overlapping boxes
            sorted_boxes = [
                b for b in sorted_boxes
                if self._calculate_iou_box(best, b) < iou_threshold
            ]
        
        return kept
    
    def _apply_nms_masks(
        self,
        masks: List[DetectionMask],
        iou_threshold: float
    ) -> List[DetectionMask]:
        """Apply NMS to masks based on IoU."""
        if not masks:
            return []
        
        sorted_masks = sorted(masks, key=lambda m: m.confidence, reverse=True)
        
        kept = []
        while sorted_masks:
            best = sorted_masks.pop(0)
            kept.append(best)
            
            sorted_masks = [
                m for m in sorted_masks
                if self._calculate_iou_mask(best.mask, m.mask) < iou_threshold
            ]
        
        return kept
    
    def _calculate_iou_box(self, box1: BoundingBox, box2: BoundingBox) -> float:
        """Calculate IoU between two boxes."""
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = box1.area + box2.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_iou_mask(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Calculate IoU between two masks."""
        intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
        union = np.logical_or(mask1 > 0, mask2 > 0).sum()
        
        return intersection / union if union > 0 else 0.0
    
    def _has_matching_box(
        self,
        box: BoundingBox,
        boxes: List[BoundingBox],
        iou_threshold: float
    ) -> bool:
        """Check if box has a match in list."""
        for other in boxes:
            if self._calculate_iou_box(box, other) >= iou_threshold:
                return True
        return False
    
    def _group_similar_boxes(
        self,
        boxes: List[BoundingBox],
        iou_threshold: float
    ) -> List[List[BoundingBox]]:
        """Group boxes that overlap above threshold."""
        groups = []
        used = set()
        
        for i, box in enumerate(boxes):
            if i in used:
                continue
            
            group = [box]
            used.add(i)
            
            for j, other in enumerate(boxes):
                if j in used:
                    continue
                if self._calculate_iou_box(box, other) >= iou_threshold:
                    group.append(other)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def get_supported_prompts(self) -> List[str]:
        """Get prompts supported by all strategies."""
        if not self._strategies:
            return ["tree", "building"]
        
        # Return intersection of all strategy prompts
        prompt_sets = [
            set(s.get_supported_prompts()) for s in self._strategies.values()
        ]
        
        common = prompt_sets[0]
        for ps in prompt_sets[1:]:
            common = common.intersection(ps)
        
        return list(common) if common else ["tree", "building"]
