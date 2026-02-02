# -*- coding: utf-8 -*-
"""
Intersection Calculator

DETERMINISTIC spatial intersection logic.

Takes detection outputs (masks, boxes) and line/route geometries,
calculates geometric intersections using rule-based math.

No AI/ML - pure computational geometry.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Union
from enum import Enum
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class IntersectionResult:
    """Result of intersection calculation."""
    intersects: bool
    intersection_area: float = 0.0
    intersection_percentage: float = 0.0
    overlap_polygon: Optional[Any] = None  # Shapely geometry
    object_id: str = ""
    object_label: str = ""
    distance_to_line: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "intersects": self.intersects,
            "intersection_area": self.intersection_area,
            "intersection_percentage": self.intersection_percentage,
            "object_id": self.object_id,
            "object_label": self.object_label,
            "distance_to_line": self.distance_to_line,
        }


class IntersectionCalculator:
    """
    Calculates geometric intersections between detected objects and routes.
    
    This is DETERMINISTIC logic:
    - Same detection + same route = same intersection result
    - Uses computational geometry (Shapely)
    - No machine learning involved
    
    Usage:
        calculator = IntersectionCalculator(buffer_distance=2.5)
        
        # From detection result
        intersections = calculator.calculate(
            detection_result=result,
            route_geometry=line_geometry
        )
    """
    
    def __init__(
        self,
        buffer_distance: float = 2.5,  # meters
        use_adaptive_buffer: bool = True,
        tree_buffer_multiplier: float = 1.2,
        building_buffer_multiplier: float = 0.8,
    ):
        """
        Initialize intersection calculator.
        
        Args:
            buffer_distance: Default buffer around route (meters)
            use_adaptive_buffer: Adjust buffer based on object type/size
            tree_buffer_multiplier: Buffer multiplier for trees
            building_buffer_multiplier: Buffer multiplier for buildings
        """
        self.buffer_distance = buffer_distance
        self.use_adaptive_buffer = use_adaptive_buffer
        self.tree_buffer_multiplier = tree_buffer_multiplier
        self.building_buffer_multiplier = building_buffer_multiplier
    
    def calculate(
        self,
        detection_masks: List[np.ndarray],
        detection_labels: List[str],
        route_geometry: Any,  # Shapely LineString or Polygon
        geo_transform: Optional[Tuple] = None,
    ) -> List[IntersectionResult]:
        """
        Calculate intersections between detected objects and route.
        
        Args:
            detection_masks: List of binary masks from detection
            detection_labels: Labels for each detection
            route_geometry: Shapely geometry representing the route
            geo_transform: Optional georeference transform for real-world coords
            
        Returns:
            List of IntersectionResult for each detected object
        """
        try:
            from shapely.geometry import Polygon, LineString, mapping
            from shapely.ops import unary_union
        except ImportError:
            logger.error("Shapely required for intersection calculation")
            return []
        
        results = []
        
        # Buffer the route
        buffered_route = route_geometry.buffer(self.buffer_distance)
        
        for i, (mask, label) in enumerate(zip(detection_masks, detection_labels)):
            # Convert mask to polygon
            object_polygon = self._mask_to_polygon(mask, geo_transform)
            
            if object_polygon is None:
                continue
            
            # Calculate adaptive buffer if enabled
            if self.use_adaptive_buffer:
                effective_buffer = self._get_adaptive_buffer(label, mask)
                buffered_route = route_geometry.buffer(effective_buffer)
            
            # Calculate intersection
            if object_polygon.intersects(buffered_route):
                intersection = object_polygon.intersection(buffered_route)
                
                results.append(IntersectionResult(
                    intersects=True,
                    intersection_area=intersection.area,
                    intersection_percentage=(intersection.area / object_polygon.area) * 100,
                    overlap_polygon=intersection,
                    object_id=f"obj_{i}",
                    object_label=label,
                    distance_to_line=0.0,
                ))
            else:
                # Calculate distance to route
                distance = object_polygon.distance(route_geometry)
                
                results.append(IntersectionResult(
                    intersects=False,
                    object_id=f"obj_{i}",
                    object_label=label,
                    distance_to_line=distance,
                ))
        
        return results
    
    def _mask_to_polygon(
        self,
        mask: np.ndarray,
        geo_transform: Optional[Tuple] = None
    ) -> Optional[Any]:
        """Convert binary mask to Shapely polygon."""
        try:
            import cv2
            from shapely.geometry import Polygon
            
            # Find contours
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if not contours:
                return None
            
            # Use largest contour
            largest = max(contours, key=cv2.contourArea)
            
            if len(largest) < 3:
                return None
            
            # Convert to polygon coordinates
            coords = [(int(p[0][0]), int(p[0][1])) for p in largest]
            
            # Apply geo transform if provided
            if geo_transform:
                coords = self._apply_geo_transform(coords, geo_transform)
            
            return Polygon(coords)
            
        except Exception as e:
            logger.error(f"Failed to convert mask to polygon: {e}")
            return None
    
    def _apply_geo_transform(
        self,
        coords: List[Tuple[int, int]],
        geo_transform: Tuple
    ) -> List[Tuple[float, float]]:
        """Apply georeference transform to pixel coordinates."""
        # geo_transform: (x_origin, pixel_width, 0, y_origin, 0, pixel_height)
        x_origin, pixel_width, _, y_origin, _, pixel_height = geo_transform
        
        transformed = []
        for x, y in coords:
            geo_x = x_origin + x * pixel_width
            geo_y = y_origin + y * pixel_height
            transformed.append((geo_x, geo_y))
        
        return transformed
    
    def _get_adaptive_buffer(self, label: str, mask: np.ndarray) -> float:
        """Calculate adaptive buffer based on object type and size."""
        base_buffer = self.buffer_distance
        
        # Object-type multiplier
        label_lower = label.lower()
        if "tree" in label_lower:
            multiplier = self.tree_buffer_multiplier
        elif "building" in label_lower or "structure" in label_lower:
            multiplier = self.building_buffer_multiplier
        else:
            multiplier = 1.0
        
        # Size adjustment (larger objects may need smaller relative buffer)
        area = np.sum(mask > 0)
        if area > 10000:  # Large object
            size_factor = 0.9
        elif area < 1000:  # Small object
            size_factor = 1.2
        else:
            size_factor = 1.0
        
        return base_buffer * multiplier * size_factor
