# -*- coding: utf-8 -*-
"""
Base Post-Processor Interface

Abstract base class for all post-processing steps.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging

from ..base import DetectionResult

logger = logging.getLogger(__name__)


class PostProcessor(ABC):
    """
    Abstract base class for post-processing steps.
    
    Each post-processor takes a DetectionResult and returns a modified
    DetectionResult. Processors can be chained in a pipeline.
    
    Usage:
        class MyProcessor(PostProcessor):
            def process(self, result: DetectionResult) -> DetectionResult:
                # Modify and return result
                return modified_result
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self.enabled = True
    
    @abstractmethod
    def process(self, result: DetectionResult) -> DetectionResult:
        """
        Process detection result.
        
        Args:
            result: Input DetectionResult
            
        Returns:
            Processed DetectionResult
        """
        pass
    
    def __call__(self, result: DetectionResult) -> DetectionResult:
        """Allow calling processor as function."""
        if not self.enabled:
            return result
        
        logger.debug(f"Running post-processor: {self.name}")
        
        input_count = result.num_detections
        processed = self.process(result)
        output_count = processed.num_detections
        
        if input_count != output_count:
            logger.debug(f"  {self.name}: {input_count} -> {output_count} detections")
        
        return processed
    
    def enable(self) -> None:
        """Enable this processor."""
        self.enabled = True
    
    def disable(self) -> None:
        """Disable this processor."""
        self.enabled = False
    
    def get_config(self) -> Dict[str, Any]:
        """Get processor configuration."""
        return self.config
    
    def set_config(self, config: Dict[str, Any]) -> None:
        """Update processor configuration."""
        self.config.update(config)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', enabled={self.enabled})"
