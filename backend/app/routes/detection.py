# -*- coding: utf-8 -*-
"""
Detection API Routes

FastAPI routes for detection operations.
"""

from typing import Dict, Any, Optional, List
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query, UploadFile, File
from pydantic import BaseModel, Field
import logging
import os
from pathlib import Path
from datetime import datetime

from ..detection import (
    ModelRegistry,
    DetectionConfig,
    FeatureFlags
)
from ..detection.postprocessing import EnhancedPostProcessor
from ..detection.strategies import register_all_strategies
from ..detection.testing import ABTestRunner, ABTestConfig, TestCase

logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter(prefix="/detection", tags=["detection"])

# Register strategies on module load
register_all_strategies()


# ============================================================================
# Request/Response Models
# ============================================================================

class DetectionRequest(BaseModel):
    """Request model for detection."""
    
    image_path: str = Field(..., description="Path to image file")
    prompts: List[str] = Field(
        default=["tree", "building", "obstacle"],
        description="Text prompts for detection"
    )
    strategy: str = Field(default="samgeo", description="Detection strategy")
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    use_postprocessing: bool = Field(default=True)
    object_type: str = Field(default="default", description="Object type for adaptive thresholds")


class DetectionResponse(BaseModel):
    """Response model for detection."""
    
    success: bool
    detection_count: int
    inference_time_ms: float
    strategy_used: str
    prompts_used: List[str]
    masks: List[Dict[str, Any]]
    metadata: Dict[str, Any] = {}
    error: Optional[str] = None


class ABTestRequest(BaseModel):
    """Request model for A/B testing."""
    
    name: str = Field(..., description="Test name")
    strategy_a: str = Field(default="samgeo")
    strategy_b: str = Field(default="yolo")
    image_paths: List[str] = Field(..., description="Images to test")
    prompts: List[str] = Field(default=["tree", "building"])


class ABTestResponse(BaseModel):
    """Response model for A/B testing."""
    
    success: bool
    winner: Optional[str]
    summary: str
    metrics_a: Dict[str, float]
    metrics_b: Dict[str, float]
    error: Optional[str] = None


class StrategyListResponse(BaseModel):
    """Response model for listing strategies."""
    
    strategies: List[str]
    default_strategy: str
    descriptions: Dict[str, str]


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str
    version: str
    strategies_loaded: int
    gpu_available: bool


# ============================================================================
# Routes
# ============================================================================

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check detection service health."""
    
    registry = ModelRegistry()
    
    # Check GPU
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except:
        pass
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        strategies_loaded=len(registry.list()),
        gpu_available=gpu_available
    )


@router.get("/strategies", response_model=StrategyListResponse)
async def list_strategies():
    """List available detection strategies."""
    
    registry = ModelRegistry()
    strategies = registry.list()
    
    descriptions = {
        "samgeo": "SAMGeo - Geo-native segmentation with GroundingDINO + SAM",
        "yolo": "YOLOv8 - Fast object detection",
        "langsam": "LangSAM - Language-guided segmentation",
        "sahi": "SAHI - Slicing Aided Hyper Inference for small objects",
        "ensemble": "Ensemble - Multi-model fusion"
    }
    
    return StrategyListResponse(
        strategies=strategies,
        default_strategy="samgeo",
        descriptions={s: descriptions.get(s, "No description") for s in strategies}
    )


@router.post("/detect", response_model=DetectionResponse)
async def detect(request: DetectionRequest):
    """
    Run detection on an image.
    
    Uses the specified strategy (or default SAMGeo) to detect objects
    based on text prompts.
    """
    
    # Validate image exists
    if not os.path.exists(request.image_path):
        raise HTTPException(status_code=404, detail=f"Image not found: {request.image_path}")
    
    registry = ModelRegistry()
    
    # Get strategy
    strategy_class = registry.get(request.strategy)
    if not strategy_class:
        raise HTTPException(
            status_code=400, 
            detail=f"Unknown strategy: {request.strategy}. Available: {registry.list()}"
        )
    
    try:
        # Initialize strategy
        strategy = strategy_class()
        
        # Run detection
        result = strategy.detect(
            request.image_path,
            request.prompts
        )
        
        # Apply post-processing if enabled
        if request.use_postprocessing:
            postprocessor = EnhancedPostProcessor(
                object_type=request.object_type,
                custom_config={"confidence_threshold": request.confidence_threshold}
            )
            result = postprocessor.process(result)
        
        # Convert masks to serializable format
        masks_data = []
        for i, mask in enumerate(result.masks):
            masks_data.append({
                "id": i,
                "label": mask.label,
                "confidence": mask.confidence,
                "area_pixels": mask.area_pixels,
                # Don't include raw mask array in response
            })
        
        return DetectionResponse(
            success=True,
            detection_count=len(result.masks),
            inference_time_ms=result.inference_time_ms,
            strategy_used=result.strategy_name,
            prompts_used=result.prompts_used,
            masks=masks_data,
            metadata=result.metadata
        )
        
    except Exception as e:
        logger.exception(f"Detection failed: {e}")
        return DetectionResponse(
            success=False,
            detection_count=0,
            inference_time_ms=0,
            strategy_used=request.strategy,
            prompts_used=request.prompts,
            masks=[],
            error=str(e)
        )


@router.post("/detect/batch")
async def detect_batch(
    image_paths: List[str],
    prompts: List[str] = Query(default=["tree", "building"]),
    strategy: str = Query(default="samgeo"),
    background_tasks: BackgroundTasks = None
):
    """
    Run batch detection on multiple images.
    
    Returns immediately with a task ID for checking status.
    """
    
    # Validate images exist
    missing = [p for p in image_paths if not os.path.exists(p)]
    if missing:
        raise HTTPException(
            status_code=404, 
            detail=f"Images not found: {missing}"
        )
    
    # Create task ID
    task_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # TODO: Queue batch processing task
    # This would typically use Celery or similar
    
    return {
        "task_id": task_id,
        "status": "queued",
        "image_count": len(image_paths)
    }


@router.post("/ab-test", response_model=ABTestResponse)
async def run_ab_test(request: ABTestRequest):
    """
    Run A/B test comparing two detection strategies.
    
    Compares strategies on provided images and returns metrics.
    """
    
    # Validate images exist
    missing = [p for p in request.image_paths if not os.path.exists(p)]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Images not found: {missing}"
        )
    
    try:
        # Create test config
        config = ABTestConfig(
            name=request.name,
            strategy_a=request.strategy_a,
            strategy_b=request.strategy_b,
            prompts=request.prompts
        )
        
        # Create runner and add test cases
        runner = ABTestRunner(config)
        for img_path in request.image_paths:
            runner.add_test_case(TestCase(image_path=img_path))
        
        # Run test
        result = runner.run()
        
        return ABTestResponse(
            success=True,
            winner=result.winner,
            summary=result.summary,
            metrics_a=result.metrics_a,
            metrics_b=result.metrics_b
        )
        
    except Exception as e:
        logger.exception(f"A/B test failed: {e}")
        return ABTestResponse(
            success=False,
            winner=None,
            summary="",
            metrics_a={},
            metrics_b={},
            error=str(e)
        )


@router.get("/config")
async def get_config():
    """Get current detection configuration."""
    
    config = DetectionConfig()
    flags = FeatureFlags()
    
    return {
        "detection": {
            "default_strategy": config.default_strategy,
            "confidence_threshold": config.confidence_threshold,
            "nms_iou_threshold": config.nms_iou_threshold,
            "max_detections": config.max_detections
        },
        "feature_flags": {
            "use_enhanced_pipeline": flags.use_enhanced_pipeline,
            "enable_ab_testing": flags.enable_ab_testing,
            "use_samgeo": flags.use_samgeo,
            "use_ensemble": flags.use_ensemble
        }
    }


@router.put("/config/flags")
async def update_feature_flags(
    use_enhanced_pipeline: Optional[bool] = None,
    enable_ab_testing: Optional[bool] = None,
    use_samgeo: Optional[bool] = None,
    use_ensemble: Optional[bool] = None
):
    """Update feature flags for A/B testing."""
    
    flags = FeatureFlags()
    
    if use_enhanced_pipeline is not None:
        flags.use_enhanced_pipeline = use_enhanced_pipeline
    if enable_ab_testing is not None:
        flags.enable_ab_testing = enable_ab_testing
    if use_samgeo is not None:
        flags.use_samgeo = use_samgeo
    if use_ensemble is not None:
        flags.use_ensemble = use_ensemble
    
    return {
        "success": True,
        "updated_flags": {
            "use_enhanced_pipeline": flags.use_enhanced_pipeline,
            "enable_ab_testing": flags.enable_ab_testing,
            "use_samgeo": flags.use_samgeo,
            "use_ensemble": flags.use_ensemble
        }
    }


@router.post("/detect/geojson")
async def detect_to_geojson(request: DetectionRequest):
    """
    Run detection and return results as GeoJSON.
    
    Useful for GIS integration.
    """
    
    from ..detection.postprocessing.refinement import PolygonExtractor
    
    # First run detection
    detect_response = await detect(request)
    
    if not detect_response.success:
        raise HTTPException(status_code=500, detail=detect_response.error)
    
    # Get full result for GeoJSON conversion
    # (This is a simplified example - in production you'd cache the result)
    registry = ModelRegistry()
    strategy_class = registry.get(request.strategy)
    strategy = strategy_class()
    result = strategy.detect(request.image_path, request.prompts)
    
    # Apply post-processing
    if request.use_postprocessing:
        postprocessor = EnhancedPostProcessor(object_type=request.object_type)
        result = postprocessor.process(result)
    
    # Convert to GeoJSON
    extractor = PolygonExtractor()
    geojson = extractor.to_geojson(result)
    
    return geojson
