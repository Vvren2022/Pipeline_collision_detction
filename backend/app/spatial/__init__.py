# -*- coding: utf-8 -*-
"""
Spatial Analysis Module

ARCHITECTURE PRINCIPLE:
-----------------------
This module handles ALL spatial analysis and risk assessment
using DETERMINISTIC logic (not AI).

The Detection Engine (AI) detects objects → outputs masks, boxes, labels
The Spatial Module (deterministic) calculates → intersections, clearances, risk

Risk is computed via:
- Geometric intersection calculations
- Buffer zone analysis
- Clearance distance rules
- Object-type-specific spatial rules

All logic here is:
- Deterministic (same input → same output)
- Testable with exact expected values
- Rule-based, not learned
- Auditable and explainable
"""

from .intersection import IntersectionCalculator
from .clearance import ClearanceAnalyzer
from .risk_assessment import RiskAssessment, RiskLevel

__all__ = [
    "IntersectionCalculator",
    "ClearanceAnalyzer",
    "RiskAssessment",
    "RiskLevel",
]
