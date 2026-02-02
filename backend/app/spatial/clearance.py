# -*- coding: utf-8 -*-
"""
Clearance Analyzer

DETERMINISTIC clearance distance analysis.

Calculates clearance distances between detected objects and infrastructure
using geometric rules, not AI predictions.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ClearanceStatus(Enum):
    """Clearance status based on distance thresholds."""
    SAFE = "safe"           # Above minimum clearance
    WARNING = "warning"     # Within warning threshold
    VIOLATION = "violation" # Below minimum clearance


@dataclass
class ClearanceConfig:
    """Configuration for clearance requirements by object type."""
    object_type: str
    min_horizontal_clearance: float  # meters
    min_vertical_clearance: float    # meters
    warning_threshold: float         # meters (distance at which to warn)
    
    @classmethod
    def for_trees(cls) -> "ClearanceConfig":
        """Default clearance config for trees."""
        return cls(
            object_type="tree",
            min_horizontal_clearance=2.5,
            min_vertical_clearance=4.0,
            warning_threshold=5.0,
        )
    
    @classmethod
    def for_buildings(cls) -> "ClearanceConfig":
        """Default clearance config for buildings."""
        return cls(
            object_type="building",
            min_horizontal_clearance=3.0,
            min_vertical_clearance=5.0,
            warning_threshold=6.0,
        )
    
    @classmethod
    def for_vegetation(cls) -> "ClearanceConfig":
        """Default clearance config for vegetation."""
        return cls(
            object_type="vegetation",
            min_horizontal_clearance=1.5,
            min_vertical_clearance=3.0,
            warning_threshold=3.5,
        )


@dataclass
class ClearanceResult:
    """Result of clearance analysis for a single object."""
    object_id: str
    object_label: str
    horizontal_distance: float
    vertical_distance: Optional[float]
    status: ClearanceStatus
    clearance_deficit: float  # How much below minimum (0 if safe)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "object_label": self.object_label,
            "horizontal_distance": self.horizontal_distance,
            "vertical_distance": self.vertical_distance,
            "status": self.status.value,
            "clearance_deficit": self.clearance_deficit,
        }


class ClearanceAnalyzer:
    """
    Analyzes clearance distances using DETERMINISTIC rules.
    
    Takes detection results and calculates whether objects
    meet clearance requirements based on configurable thresholds.
    
    No AI/ML - pure rule-based logic:
    - distance < min_clearance → VIOLATION
    - distance < warning_threshold → WARNING  
    - distance >= warning_threshold → SAFE
    """
    
    def __init__(
        self,
        default_config: Optional[ClearanceConfig] = None,
        configs_by_type: Optional[Dict[str, ClearanceConfig]] = None,
    ):
        """
        Initialize clearance analyzer.
        
        Args:
            default_config: Default clearance config for unknown types
            configs_by_type: Dict mapping object types to their configs
        """
        self.default_config = default_config or ClearanceConfig(
            object_type="default",
            min_horizontal_clearance=2.0,
            min_vertical_clearance=4.0,
            warning_threshold=4.0,
        )
        
        self.configs_by_type = configs_by_type or {
            "tree": ClearanceConfig.for_trees(),
            "building": ClearanceConfig.for_buildings(),
            "vegetation": ClearanceConfig.for_vegetation(),
        }
    
    def analyze(
        self,
        detections: List[Dict[str, Any]],
        reference_geometry: Any,  # Shapely geometry (line/polygon)
        heights: Optional[List[float]] = None,
    ) -> List[ClearanceResult]:
        """
        Analyze clearance for all detections.
        
        Args:
            detections: List of detection dicts with 'polygon', 'label', 'id'
            reference_geometry: The infrastructure geometry to check against
            heights: Optional height values for vertical clearance
            
        Returns:
            List of ClearanceResult for each detection
        """
        results = []
        
        for i, detection in enumerate(detections):
            object_id = detection.get("id", f"obj_{i}")
            label = detection.get("label", "unknown")
            polygon = detection.get("polygon")
            
            if polygon is None:
                continue
            
            # Get config for this object type
            config = self._get_config_for_type(label)
            
            # Calculate horizontal distance
            h_distance = polygon.distance(reference_geometry)
            
            # Get vertical distance if available
            v_distance = heights[i] if heights and i < len(heights) else None
            
            # Determine status using DETERMINISTIC rules
            status, deficit = self._determine_status(
                h_distance, v_distance, config
            )
            
            results.append(ClearanceResult(
                object_id=object_id,
                object_label=label,
                horizontal_distance=h_distance,
                vertical_distance=v_distance,
                status=status,
                clearance_deficit=deficit,
            ))
        
        return results
    
    def _get_config_for_type(self, label: str) -> ClearanceConfig:
        """Get clearance config for object type."""
        label_lower = label.lower()
        
        for type_key, config in self.configs_by_type.items():
            if type_key in label_lower:
                return config
        
        return self.default_config
    
    def _determine_status(
        self,
        h_distance: float,
        v_distance: Optional[float],
        config: ClearanceConfig,
    ) -> Tuple[ClearanceStatus, float]:
        """
        Determine clearance status using DETERMINISTIC rules.
        
        Rules (evaluated in order):
        1. If horizontal distance < min_horizontal_clearance → VIOLATION
        2. If vertical distance exists and < min_vertical_clearance → VIOLATION
        3. If horizontal distance < warning_threshold → WARNING
        4. Otherwise → SAFE
        """
        # Check horizontal clearance
        if h_distance < config.min_horizontal_clearance:
            deficit = config.min_horizontal_clearance - h_distance
            return ClearanceStatus.VIOLATION, deficit
        
        # Check vertical clearance if available
        if v_distance is not None and v_distance < config.min_vertical_clearance:
            deficit = config.min_vertical_clearance - v_distance
            return ClearanceStatus.VIOLATION, deficit
        
        # Check warning threshold
        if h_distance < config.warning_threshold:
            return ClearanceStatus.WARNING, 0.0
        
        # Safe
        return ClearanceStatus.SAFE, 0.0
    
    def get_violations(self, results: List[ClearanceResult]) -> List[ClearanceResult]:
        """Filter results to only violations."""
        return [r for r in results if r.status == ClearanceStatus.VIOLATION]
    
    def get_warnings(self, results: List[ClearanceResult]) -> List[ClearanceResult]:
        """Filter results to only warnings."""
        return [r for r in results if r.status == ClearanceStatus.WARNING]
    
    def summarize(self, results: List[ClearanceResult]) -> Dict[str, Any]:
        """Generate summary statistics for clearance results."""
        violations = self.get_violations(results)
        warnings = self.get_warnings(results)
        
        return {
            "total_objects": len(results),
            "violations": len(violations),
            "warnings": len(warnings),
            "safe": len(results) - len(violations) - len(warnings),
            "max_deficit": max((r.clearance_deficit for r in results), default=0),
            "violation_details": [v.to_dict() for v in violations],
        }
