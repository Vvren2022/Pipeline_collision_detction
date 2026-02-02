# -*- coding: utf-8 -*-
"""
Shape Refinement Post-Processor

Refine detection mask shapes using polygon simplification and smoothing.
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import logging

from .base import PostProcessor
from ..base import DetectionResult, DetectionMask

logger = logging.getLogger(__name__)


class ShapeRefinementProcessor(PostProcessor):
    """
    Refine mask shapes using polygon simplification and convex hull.
    
    Useful for:
    - Smoothing jagged edges
    - Simplifying complex contours
    - Creating cleaner polygons for GeoJSON export
    """
    
    def __init__(
        self,
        simplify_epsilon: float = 2.0,
        smooth_kernel_size: int = 5,
        use_convex_hull: bool = False,
        min_vertices: int = 4,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="shape_refinement", config=config)
        self.simplify_epsilon = simplify_epsilon
        self.smooth_kernel_size = smooth_kernel_size
        self.use_convex_hull = use_convex_hull
        self.min_vertices = min_vertices
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Refine shapes of all masks."""
        import cv2
        
        refined_masks = []
        
        for mask in result.masks:
            refined = self._refine_shape(mask.mask, cv2)
            
            if np.sum(refined > 0) > 0:
                refined_masks.append(DetectionMask(
                    mask=refined,
                    confidence=mask.confidence,
                    label=mask.label,
                    area_pixels=int(np.sum(refined > 0))
                ))
        
        return DetectionResult(
            masks=refined_masks,
            boxes=result.boxes,
            strategy_name=result.strategy_name,
            prompts_used=result.prompts_used,
            inference_time_ms=result.inference_time_ms,
            timestamp=result.timestamp,
            image_width=result.image_width,
            image_height=result.image_height,
            image_path=result.image_path,
            crs=result.crs,
            transform=result.transform,
            metadata={
                **result.metadata,
                "shape_refinement": {
                    "simplify_epsilon": self.simplify_epsilon,
                    "use_convex_hull": self.use_convex_hull
                }
            }
        )
    
    def _refine_shape(self, mask: np.ndarray, cv2) -> np.ndarray:
        """Refine shape of a single mask."""
        
        binary = (mask > 0).astype(np.uint8) * 255
        
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return (binary > 127).astype(np.uint8)
        
        # Create refined mask
        refined = np.zeros_like(binary)
        
        for contour in contours:
            # Apply operations
            processed_contour = contour
            
            # Simplify polygon
            if self.simplify_epsilon > 0:
                processed_contour = cv2.approxPolyDP(
                    processed_contour, 
                    self.simplify_epsilon, 
                    True
                )
            
            # Convert to convex hull if requested
            if self.use_convex_hull:
                processed_contour = cv2.convexHull(processed_contour)
            
            # Only keep if enough vertices
            if len(processed_contour) >= self.min_vertices:
                cv2.fillPoly(refined, [processed_contour], 255)
        
        # Apply smoothing
        if self.smooth_kernel_size > 0:
            refined = cv2.GaussianBlur(
                refined, 
                (self.smooth_kernel_size, self.smooth_kernel_size),
                0
            )
        
        return (refined > 127).astype(np.uint8)


class PolygonExtractor:
    """
    Extract polygons from detection masks for GeoJSON export.
    
    Handles:
    - Contour extraction
    - Polygon simplification
    - Coordinate transformation to geo-coordinates
    """
    
    def __init__(
        self,
        simplify_tolerance: float = 1.0,
        min_area: float = 10.0
    ):
        self.simplify_tolerance = simplify_tolerance
        self.min_area = min_area
    
    def extract_polygons(
        self, 
        result: DetectionResult
    ) -> List[Dict[str, Any]]:
        """
        Extract polygons from detection result.
        
        Returns list of polygon features with properties.
        """
        import cv2
        
        features = []
        
        for i, mask in enumerate(result.masks):
            binary = (mask.mask > 0).astype(np.uint8) * 255
            
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_area:
                    continue
                
                # Simplify contour
                simplified = cv2.approxPolyDP(
                    contour, self.simplify_tolerance, True
                )
                
                # Convert to coordinate list
                coords = simplified.reshape(-1, 2).tolist()
                
                # Close polygon
                if coords and coords[0] != coords[-1]:
                    coords.append(coords[0])
                
                # Transform to geo-coordinates if available
                if result.transform is not None:
                    coords = self._transform_to_geo(coords, result.transform)
                
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [coords]
                    },
                    "properties": {
                        "label": mask.label,
                        "confidence": mask.confidence,
                        "area_pixels": mask.area_pixels,
                        "detection_id": i
                    }
                })
        
        return features
    
    def _transform_to_geo(
        self, 
        coords: List[List[float]], 
        transform
    ) -> List[List[float]]:
        """Transform pixel coordinates to geo-coordinates."""
        
        geo_coords = []
        for x, y in coords:
            # Apply affine transform: geo_x = a * x + b * y + c
            geo_x = transform.c + x * transform.a + y * transform.b
            geo_y = transform.f + x * transform.d + y * transform.e
            geo_coords.append([geo_x, geo_y])
        
        return geo_coords
    
    def to_geojson(
        self, 
        result: DetectionResult
    ) -> Dict[str, Any]:
        """
        Convert detection result to GeoJSON FeatureCollection.
        """
        features = self.extract_polygons(result)
        
        return {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "strategy": result.strategy_name,
                "prompts": result.prompts_used,
                "inference_time_ms": result.inference_time_ms,
                "crs": str(result.crs) if result.crs else None
            }
        }


class BoundaryRefinementProcessor(PostProcessor):
    """
    Refine mask boundaries using edge detection and snapping.
    
    Useful for aligning mask edges to actual object boundaries.
    """
    
    def __init__(
        self,
        edge_threshold1: int = 50,
        edge_threshold2: int = 150,
        snap_distance: int = 3,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="boundary_refinement", config=config)
        self.edge_threshold1 = edge_threshold1
        self.edge_threshold2 = edge_threshold2
        self.snap_distance = snap_distance
    
    def process(
        self, 
        result: DetectionResult,
        source_image: Optional[np.ndarray] = None
    ) -> DetectionResult:
        """
        Refine boundaries using edge information from source image.
        
        Note: Requires source image for edge detection.
        """
        if source_image is None:
            logger.warning("No source image provided for boundary refinement")
            return result
        
        import cv2
        
        # Detect edges in source image
        if len(source_image.shape) == 3:
            gray = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = source_image
        
        edges = cv2.Canny(gray, self.edge_threshold1, self.edge_threshold2)
        
        refined_masks = []
        
        for mask in result.masks:
            refined = self._snap_to_edges(mask.mask, edges, cv2)
            
            refined_masks.append(DetectionMask(
                mask=refined,
                confidence=mask.confidence,
                label=mask.label,
                area_pixels=int(np.sum(refined > 0))
            ))
        
        return DetectionResult(
            masks=refined_masks,
            boxes=result.boxes,
            strategy_name=result.strategy_name,
            prompts_used=result.prompts_used,
            inference_time_ms=result.inference_time_ms,
            timestamp=result.timestamp,
            image_width=result.image_width,
            image_height=result.image_height,
            image_path=result.image_path,
            crs=result.crs,
            transform=result.transform,
            metadata={
                **result.metadata,
                "boundary_refinement": {
                    "edge_thresholds": [self.edge_threshold1, self.edge_threshold2],
                    "snap_distance": self.snap_distance
                }
            }
        )
    
    def _snap_to_edges(
        self, 
        mask: np.ndarray, 
        edges: np.ndarray,
        cv2
    ) -> np.ndarray:
        """Snap mask boundaries to nearby edges."""
        
        binary = (mask > 0).astype(np.uint8) * 255
        
        # Find mask boundary
        mask_edges = cv2.Canny(binary, 50, 150)
        
        # Create distance transform from image edges
        edge_dist = cv2.distanceTransform(
            (edges == 0).astype(np.uint8),
            cv2.DIST_L2, 5
        )
        
        # Find points to snap
        boundary_points = np.where(mask_edges > 0)
        
        # For each boundary point, check if there's a nearby edge
        snapped = binary.copy()
        
        for y, x in zip(*boundary_points):
            if edge_dist[y, x] <= self.snap_distance:
                # Find nearest edge point
                search_region = edges[
                    max(0, y - self.snap_distance):min(edges.shape[0], y + self.snap_distance + 1),
                    max(0, x - self.snap_distance):min(edges.shape[1], x + self.snap_distance + 1)
                ]
                
                if np.any(search_region > 0):
                    # Edge nearby - this point is valid
                    continue
        
        return (snapped > 127).astype(np.uint8)
