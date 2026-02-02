# -*- coding: utf-8 -*-
"""
Risk Assessment Module

DETERMINISTIC risk calculation based on spatial analysis results.

ARCHITECTURE PRINCIPLE:
-----------------------
Risk is NOT predicted by AI. Risk is CALCULATED from:
1. Detection results (from AI) → what objects exist
2. Intersection results (deterministic) → what overlaps
3. Clearance results (deterministic) → what's too close
4. Risk rules (deterministic) → final risk level

This ensures:
- Reproducibility: Same inputs = same risk level
- Auditability: Can explain exactly why risk = X
- Testability: Can verify with exact test cases
- Transparency: No black-box AI decisions for safety
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
import logging

from .clearance import ClearanceResult, ClearanceStatus

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk levels based on deterministic rules."""
    NONE = "none"           # No obstacles in zone
    LOW = "low"             # Objects present but safe clearance
    MEDIUM = "medium"       # Warning-level clearance issues
    HIGH = "high"           # Clearance violations detected
    CRITICAL = "critical"   # Multiple/severe violations


@dataclass
class RiskFactor:
    """A single contributing factor to risk."""
    factor_type: str        # e.g., "clearance_violation", "intersection"
    description: str        # Human-readable description
    severity: float         # 0.0 to 1.0
    object_id: str
    object_label: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "description": self.description,
            "severity": self.severity,
            "object_id": self.object_id,
            "object_label": self.object_label,
        }


@dataclass
class RiskAssessment:
    """
    Complete risk assessment result.
    
    Aggregates spatial analysis results into a final risk determination
    using DETERMINISTIC rules.
    """
    risk_level: RiskLevel
    risk_score: float  # 0.0 to 1.0 numeric score
    factors: List[RiskFactor] = field(default_factory=list)
    summary: str = ""
    recommendations: List[str] = field(default_factory=list)
    
    # Source data for traceability
    num_detections: int = 0
    num_intersections: int = 0
    num_violations: int = 0
    num_warnings: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_level": self.risk_level.value,
            "risk_score": self.risk_score,
            "factors": [f.to_dict() for f in self.factors],
            "summary": self.summary,
            "recommendations": self.recommendations,
            "statistics": {
                "num_detections": self.num_detections,
                "num_intersections": self.num_intersections,
                "num_violations": self.num_violations,
                "num_warnings": self.num_warnings,
            }
        }
    
    @classmethod
    def from_spatial_analysis(
        cls,
        clearance_results: List[ClearanceResult],
        intersection_count: int = 0,
    ) -> "RiskAssessment":
        """
        Create risk assessment from spatial analysis results.
        
        Uses DETERMINISTIC rules to calculate risk:
        
        CRITICAL: 3+ violations OR any critical object (building)
        HIGH: 1-2 violations
        MEDIUM: warnings only (no violations)
        LOW: objects detected but all safe
        NONE: no objects detected
        """
        factors = []
        recommendations = []
        
        violations = [r for r in clearance_results if r.status == ClearanceStatus.VIOLATION]
        warnings = [r for r in clearance_results if r.status == ClearanceStatus.WARNING]
        
        # Collect risk factors
        for v in violations:
            severity = min(v.clearance_deficit / 5.0, 1.0)  # Scale to 0-1
            factors.append(RiskFactor(
                factor_type="clearance_violation",
                description=f"{v.object_label} violates clearance by {v.clearance_deficit:.1f}m",
                severity=severity,
                object_id=v.object_id,
                object_label=v.object_label,
            ))
        
        for w in warnings:
            factors.append(RiskFactor(
                factor_type="clearance_warning",
                description=f"{w.object_label} within warning distance",
                severity=0.3,
                object_id=w.object_id,
                object_label=w.object_label,
            ))
        
        # DETERMINISTIC risk level rules
        num_violations = len(violations)
        num_warnings = len(warnings)
        num_total = len(clearance_results)
        
        # Check for critical objects (buildings are always higher risk)
        has_building_violation = any(
            "building" in v.object_label.lower() for v in violations
        )
        
        if num_violations >= 3 or has_building_violation:
            risk_level = RiskLevel.CRITICAL
            risk_score = 1.0
            summary = f"CRITICAL: {num_violations} clearance violations detected"
            recommendations.append("Immediate review required")
            recommendations.append("Consider route modification")
        elif num_violations >= 1:
            risk_level = RiskLevel.HIGH
            risk_score = 0.7 + (num_violations * 0.1)
            summary = f"HIGH: {num_violations} clearance violation(s)"
            recommendations.append("Vegetation management recommended")
        elif num_warnings >= 1:
            risk_level = RiskLevel.MEDIUM
            risk_score = 0.4 + (num_warnings * 0.05)
            summary = f"MEDIUM: {num_warnings} objects in warning zone"
            recommendations.append("Monitor for vegetation growth")
        elif num_total > 0:
            risk_level = RiskLevel.LOW
            risk_score = 0.1
            summary = f"LOW: {num_total} objects detected, all within clearance"
        else:
            risk_level = RiskLevel.NONE
            risk_score = 0.0
            summary = "No obstacles detected in analysis zone"
        
        return cls(
            risk_level=risk_level,
            risk_score=min(risk_score, 1.0),
            factors=factors,
            summary=summary,
            recommendations=recommendations,
            num_detections=num_total,
            num_intersections=intersection_count,
            num_violations=num_violations,
            num_warnings=num_warnings,
        )


class RiskCalculator:
    """
    Calculates risk using DETERMINISTIC rules.
    
    Pipeline:
    1. Receive detection results (AI output)
    2. Run intersection analysis (deterministic)
    3. Run clearance analysis (deterministic)
    4. Apply risk rules (deterministic)
    5. Output risk assessment with full traceability
    
    No AI/ML in risk calculation - fully explainable.
    """
    
    def __init__(self):
        """Initialize risk calculator."""
        pass
    
    def calculate(
        self,
        clearance_results: List[ClearanceResult],
        intersection_count: int = 0,
    ) -> RiskAssessment:
        """
        Calculate risk from spatial analysis results.
        
        Args:
            clearance_results: Results from ClearanceAnalyzer
            intersection_count: Number of intersecting objects
            
        Returns:
            RiskAssessment with deterministic risk level
        """
        return RiskAssessment.from_spatial_analysis(
            clearance_results=clearance_results,
            intersection_count=intersection_count,
        )
    
    def explain_risk(self, assessment: RiskAssessment) -> str:
        """
        Generate human-readable explanation of risk calculation.
        
        Provides full traceability of how risk was determined.
        """
        lines = [
            f"Risk Level: {assessment.risk_level.value.upper()}",
            f"Risk Score: {assessment.risk_score:.2f}",
            "",
            "Calculation Basis:",
            f"  - Total detections: {assessment.num_detections}",
            f"  - Violations: {assessment.num_violations}",
            f"  - Warnings: {assessment.num_warnings}",
            "",
            "Applied Rules:",
        ]
        
        # Explain which rule triggered the risk level
        if assessment.risk_level == RiskLevel.CRITICAL:
            lines.append("  → CRITICAL: 3+ violations OR building violation")
        elif assessment.risk_level == RiskLevel.HIGH:
            lines.append("  → HIGH: 1-2 clearance violations")
        elif assessment.risk_level == RiskLevel.MEDIUM:
            lines.append("  → MEDIUM: Objects in warning zone only")
        elif assessment.risk_level == RiskLevel.LOW:
            lines.append("  → LOW: All objects within safe clearance")
        else:
            lines.append("  → NONE: No obstacles detected")
        
        if assessment.factors:
            lines.append("")
            lines.append("Contributing Factors:")
            for f in assessment.factors:
                lines.append(f"  - [{f.factor_type}] {f.description}")
        
        return "\n".join(lines)
