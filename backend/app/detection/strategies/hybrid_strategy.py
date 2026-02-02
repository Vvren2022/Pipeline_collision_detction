"""
Hybrid Detection Strategy: YOLOv8 + SAHI + SAM/LangSAM

This combines:
1. YOLOv8 - Fast initial object detection
2. SAHI - Slicing Aided Hyper Inference for small object detection
3. SAM/LangSAM - Precise segmentation refinement

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│                    Input Image                                   │
└─────────────────────┬───────────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌─────────────────┐     ┌─────────────────────┐
│   YOLOv8        │     │   SAHI Slicing      │
│   (Full Image)  │     │   (Tiled Detection) │
└────────┬────────┘     └──────────┬──────────┘
         │                         │
         └────────────┬────────────┘
                      ▼
          ┌───────────────────────┐
          │   NMS Merge Boxes     │
          │   (Remove Duplicates) │
          └───────────┬───────────┘
                      ▼
          ┌───────────────────────┐
          │   SAM/LangSAM         │
          │   (Refine Masks)      │
          └───────────┬───────────┘
                      ▼
          ┌───────────────────────┐
          │   Final Detections    │
          │   (Boxes + Masks)     │
          └───────────────────────┘
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import json


@dataclass
class HybridConfig:
    """Configuration for hybrid detection strategy"""
    # YOLO settings
    yolo_model: str = "yolov8n.pt"  # yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    yolo_confidence: float = 0.25
    yolo_iou_threshold: float = 0.45
    
    # SAHI settings
    slice_height: int = 256
    slice_width: int = 256
    overlap_ratio: float = 0.2
    
    # SAM settings
    sam_model_type: str = "vit_h"  # vit_h, vit_l, vit_b
    sam_checkpoint: str = "sam_vit_h_4b8939.pth"
    
    # LangSAM prompts
    text_prompts: List[str] = field(default_factory=lambda: [
        "tree", "building", "vehicle", "pole", "tower", "obstacle"
    ])
    
    # Merge settings
    nms_threshold: float = 0.5
    min_confidence: float = 0.3
    
    # Processing
    use_gpu: bool = True
    batch_size: int = 4


class SAHIProcessor:
    """SAHI - Slicing Aided Hyper Inference for small object detection"""
    
    def __init__(self, config: HybridConfig):
        self.config = config
        self.model = None
        
    def load_model(self):
        """Load YOLO model for SAHI"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.config.yolo_model)
            print(f"✓ YOLO model loaded: {self.config.yolo_model}")
            return True
        except Exception as e:
            print(f"✗ Failed to load YOLO: {e}")
            return False
    
    def get_slices(
        self, 
        image: np.ndarray
    ) -> List[Tuple[np.ndarray, int, int]]:
        """Generate overlapping slices from image"""
        h, w = image.shape[:2]
        slices = []
        
        step_h = int(self.config.slice_height * (1 - self.config.overlap_ratio))
        step_w = int(self.config.slice_width * (1 - self.config.overlap_ratio))
        
        for y in range(0, h, step_h):
            for x in range(0, w, step_w):
                # Calculate slice boundaries
                y1 = y
                y2 = min(y + self.config.slice_height, h)
                x1 = x
                x2 = min(x + self.config.slice_width, w)
                
                # Extract slice
                slice_img = image[y1:y2, x1:x2]
                
                # Pad if needed
                if slice_img.shape[0] < self.config.slice_height or slice_img.shape[1] < self.config.slice_width:
                    padded = np.zeros((self.config.slice_height, self.config.slice_width, 3), dtype=np.uint8)
                    padded[:slice_img.shape[0], :slice_img.shape[1]] = slice_img
                    slice_img = padded
                
                slices.append((slice_img, x1, y1))
        
        return slices
    
    def detect_on_slice(
        self, 
        slice_img: np.ndarray, 
        offset_x: int, 
        offset_y: int
    ) -> List[Dict]:
        """Run detection on a single slice"""
        if self.model is None:
            return []
        
        detections = []
        
        try:
            results = self.model(
                slice_img, 
                conf=self.config.yolo_confidence,
                iou=self.config.yolo_iou_threshold,
                verbose=False
            )
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    # Adjust coordinates to original image space
                    x1 += offset_x
                    y1 += offset_y
                    x2 += offset_x
                    y2 += offset_y
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                        'confidence': float(box.conf[0]),
                        'category': result.names[int(box.cls[0])],
                        'source': 'sahi'
                    })
        except Exception as e:
            pass
        
        return detections
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        """Run SAHI detection on full image"""
        if self.model is None:
            if not self.load_model():
                return []
        
        all_detections = []
        
        # 1. Full image detection
        try:
            results = self.model(
                image,
                conf=self.config.yolo_confidence,
                iou=self.config.yolo_iou_threshold,
                verbose=False
            )
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    all_detections.append({
                        'bbox': [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                        'confidence': float(box.conf[0]),
                        'category': result.names[int(box.cls[0])],
                        'source': 'yolo_full'
                    })
        except:
            pass
        
        # 2. Sliced detection for small objects
        slices = self.get_slices(image)
        
        for slice_img, offset_x, offset_y in slices:
            slice_dets = self.detect_on_slice(slice_img, offset_x, offset_y)
            all_detections.extend(slice_dets)
        
        return all_detections


class SAMRefiner:
    """SAM-based mask refinement for detected boxes"""
    
    def __init__(self, config: HybridConfig):
        self.config = config
        self.sam = None
        self.sam_predictor = None
        self.langsam = None
        
    def load_sam(self) -> bool:
        """Load SAM model"""
        try:
            from segment_anything import sam_model_registry, SamPredictor
            
            # Try to load SAM
            sam = sam_model_registry[self.config.sam_model_type](
                checkpoint=self.config.sam_checkpoint
            )
            self.sam_predictor = SamPredictor(sam)
            print("✓ SAM model loaded")
            return True
        except Exception as e:
            print(f"✗ SAM not available: {e}")
            return False
    
    def load_langsam(self) -> bool:
        """Load LangSAM model"""
        try:
            from lang_sam import LangSAM
            self.langsam = LangSAM()
            print("✓ LangSAM model loaded")
            return True
        except Exception as e:
            print(f"✗ LangSAM not available: {e}")
            return False
    
    def refine_with_sam(
        self, 
        image: np.ndarray, 
        boxes: List[Dict]
    ) -> List[Dict]:
        """Refine detections with SAM using box prompts"""
        if self.sam_predictor is None:
            if not self.load_sam():
                return boxes
        
        refined = []
        
        try:
            # Set image
            self.sam_predictor.set_image(image)
            
            for det in boxes:
                x, y, w, h = det['bbox']
                box_array = np.array([x, y, x + w, y + h])
                
                # Get mask from SAM
                masks, scores, _ = self.sam_predictor.predict(
                    box=box_array,
                    multimask_output=True
                )
                
                # Use best mask
                best_idx = np.argmax(scores)
                mask = masks[best_idx]
                
                # Get refined bounding box from mask
                coords = np.where(mask > 0)
                if len(coords[0]) > 0:
                    y_min, y_max = coords[0].min(), coords[0].max()
                    x_min, x_max = coords[1].min(), coords[1].max()
                    
                    det_refined = det.copy()
                    det_refined['bbox'] = [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]
                    det_refined['mask'] = mask.tolist() if mask.size < 10000 else None
                    det_refined['sam_score'] = float(scores[best_idx])
                    det_refined['refined'] = True
                    refined.append(det_refined)
                else:
                    refined.append(det)
                    
        except Exception as e:
            print(f"SAM refinement error: {e}")
            return boxes
        
        return refined
    
    def detect_with_langsam(
        self, 
        image: np.ndarray, 
        prompts: List[str] = None
    ) -> List[Dict]:
        """Detect objects using LangSAM text prompts"""
        if self.langsam is None:
            if not self.load_langsam():
                return []
        
        prompts = prompts or self.config.text_prompts
        detections = []
        
        try:
            from PIL import Image
            
            # Convert to PIL
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            pil_image = Image.fromarray(image_rgb)
            
            for prompt in prompts:
                try:
                    masks, boxes, phrases, logits = self.langsam.predict(
                        pil_image, prompt
                    )
                    
                    for i, (box, logit) in enumerate(zip(boxes, logits)):
                        x1, y1, x2, y2 = box.tolist()
                        
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                            'confidence': float(logit),
                            'category': prompt,
                            'source': 'langsam'
                        })
                except:
                    pass
                    
        except Exception as e:
            print(f"LangSAM error: {e}")
        
        return detections


def non_max_suppression(
    detections: List[Dict], 
    iou_threshold: float = 0.5
) -> List[Dict]:
    """Apply NMS to merge overlapping detections"""
    if not detections:
        return []
    
    # Sort by confidence
    detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    
    keep = []
    
    while detections:
        best = detections.pop(0)
        keep.append(best)
        
        # Remove overlapping boxes
        remaining = []
        for det in detections:
            iou = calculate_iou(best['bbox'], det['bbox'])
            if iou < iou_threshold:
                remaining.append(det)
        
        detections = remaining
    
    return keep


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """Calculate IoU between two boxes [x, y, w, h]"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to [x1, y1, x2, y2]
    box1_coords = [x1, y1, x1 + w1, y1 + h1]
    box2_coords = [x2, y2, x2 + w2, y2 + h2]
    
    # Intersection
    inter_x1 = max(box1_coords[0], box2_coords[0])
    inter_y1 = max(box1_coords[1], box2_coords[1])
    inter_x2 = min(box1_coords[2], box2_coords[2])
    inter_y2 = min(box1_coords[3], box2_coords[3])
    
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    
    # Union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


class HybridDetector:
    """
    Hybrid Detection: YOLOv8 + SAHI + SAM/LangSAM
    
    Pipeline:
    1. YOLOv8 full image detection
    2. SAHI sliced detection for small objects
    3. NMS to merge duplicates
    4. SAM refinement for precise masks
    5. LangSAM for additional text-prompted detection
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig()
        self.sahi = SAHIProcessor(self.config)
        self.sam_refiner = SAMRefiner(self.config)
        self.initialized = False
        
    def initialize(self):
        """Initialize all models"""
        print("\n" + "=" * 60)
        print("INITIALIZING HYBRID DETECTOR")
        print("YOLOv8 + SAHI + SAM/LangSAM")
        print("=" * 60)
        
        # Load SAHI/YOLO
        self.sahi.load_model()
        
        # Try to load SAM
        self.sam_refiner.load_sam()
        
        # Try to load LangSAM
        self.sam_refiner.load_langsam()
        
        self.initialized = True
        print("=" * 60 + "\n")
        
    def detect(
        self, 
        image: np.ndarray,
        use_sahi: bool = True,
        use_sam_refinement: bool = True,
        use_langsam: bool = True
    ) -> Dict[str, Any]:
        """
        Run hybrid detection pipeline
        
        Args:
            image: Input image (BGR)
            use_sahi: Enable SAHI sliced detection
            use_sam_refinement: Enable SAM mask refinement
            use_langsam: Enable LangSAM text-prompted detection
            
        Returns:
            Dict with detections and metadata
        """
        if not self.initialized:
            self.initialize()
        
        all_detections = []
        sources = []
        
        # Stage 1: YOLO + SAHI Detection
        if use_sahi:
            sahi_dets = self.sahi.detect(image)
            all_detections.extend(sahi_dets)
            sources.append(f"SAHI: {len(sahi_dets)}")
        
        # Stage 2: LangSAM Text-Prompted Detection
        if use_langsam and self.sam_refiner.langsam is not None:
            langsam_dets = self.sam_refiner.detect_with_langsam(image)
            all_detections.extend(langsam_dets)
            sources.append(f"LangSAM: {len(langsam_dets)}")
        
        # Stage 3: NMS to merge overlapping detections
        merged = non_max_suppression(all_detections, self.config.nms_threshold)
        
        # Stage 4: SAM Refinement
        if use_sam_refinement and self.sam_refiner.sam_predictor is not None:
            refined = self.sam_refiner.refine_with_sam(image, merged)
        else:
            refined = merged
        
        # Filter by confidence
        final = [d for d in refined if d.get('confidence', 0) >= self.config.min_confidence]
        
        return {
            'detections': final,
            'model': 'hybrid_yolo_sahi_sam',
            'total_detections': len(final),
            'sources': sources,
            'raw_count': len(all_detections),
            'after_nms': len(merged)
        }


class HybridEvaluator:
    """Evaluate hybrid detector against ground truth"""
    
    def __init__(self, output_dir: str = "data/pipeline_output"):
        self.output_dir = Path(output_dir)
        self.detector = HybridDetector()
        
    def run_evaluation(
        self,
        input_dir: str = "data/images",
        max_images: Optional[int] = None
    ) -> Dict[str, Any]:
        """Run hybrid detection and evaluate"""
        
        input_path = Path(input_dir)
        gt_dir = self.output_dir / "ground_truth"
        
        # Create output directory for hybrid detections
        hybrid_det_dir = self.output_dir / "detections_hybrid"
        hybrid_det_dir.mkdir(parents=True, exist_ok=True)
        
        # Find images
        image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
        images = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
        
        if max_images:
            images = images[:max_images]
        
        print(f"\n{'=' * 60}")
        print("HYBRID DETECTION EVALUATION")
        print(f"{'=' * 60}")
        print(f"Images: {len(images)}")
        print(f"Output: {hybrid_det_dir}")
        print(f"{'=' * 60}\n")
        
        # Initialize detector
        self.detector.initialize()
        
        # Process images
        total_tp, total_fp, total_fn = 0, 0, 0
        
        for i, image_path in enumerate(images, 1):
            print(f"[{i}/{len(images)}] {image_path.name}", end=" ")
            
            image = cv2.imread(str(image_path))
            if image is None:
                print("- Error loading")
                continue
            
            # Run hybrid detection
            result = self.detector.detect(image)
            
            # Save detections
            det_path = hybrid_det_dir / f"{image_path.stem}_detections.json"
            with open(det_path, 'w') as f:
                # Remove mask data for JSON serialization
                clean_dets = []
                for d in result['detections']:
                    clean_d = {k: v for k, v in d.items() if k != 'mask'}
                    clean_dets.append(clean_d)
                result['detections'] = clean_dets
                json.dump(result, f, indent=2)
            
            # Load ground truth and evaluate
            gt_path = gt_dir / f"{image_path.stem}_gt.json"
            if gt_path.exists():
                with open(gt_path) as f:
                    gt_data = json.load(f)
                
                gt_annotations = gt_data.get('annotations', [])
                
                # Calculate metrics
                tp, fp, fn = self._match_detections(
                    result['detections'], 
                    gt_annotations
                )
                
                total_tp += tp
                total_fp += fp
                total_fn += fn
                
                print(f"→ {len(result['detections'])} dets (TP:{tp} FP:{fp} FN:{fn})")
            else:
                print(f"→ {len(result['detections'])} detections")
        
        # Calculate final metrics
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        results = {
            'model': 'hybrid_yolo_sahi_sam',
            'total_images': len(images),
            'aggregate_metrics': {
                'TP': total_tp,
                'FP': total_fp,
                'FN': total_fn,
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1_score': round(f1, 4)
            }
        }
        
        # Print results
        print(f"\n{'=' * 60}")
        print("HYBRID DETECTOR RESULTS")
        print(f"{'=' * 60}")
        print(f"┌─────────────────────────────────────────────────────────┐")
        print(f"│  Model: YOLOv8 + SAHI + SAM/LangSAM                     │")
        print(f"├─────────────────────────────────────────────────────────┤")
        print(f"│  True Positives (TP):   {total_tp:>8}                        │")
        print(f"│  False Positives (FP):  {total_fp:>8}                        │")
        print(f"│  False Negatives (FN):  {total_fn:>8}                        │")
        print(f"├─────────────────────────────────────────────────────────┤")
        print(f"│  Precision:             {precision:>8.4f}                        │")
        print(f"│  Recall:                {recall:>8.4f}                        │")
        print(f"│  F1 Score:              {f1:>8.4f}                        │")
        print(f"└─────────────────────────────────────────────────────────┘")
        print(f"{'=' * 60}\n")
        
        # Save results
        results_path = self.output_dir / "hybrid_evaluation.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def _match_detections(
        self,
        detections: List[Dict],
        ground_truth: List[Dict],
        iou_threshold: float = 0.5
    ) -> Tuple[int, int, int]:
        """Match detections to ground truth"""
        if not ground_truth:
            return 0, len(detections), 0
        if not detections:
            return 0, 0, len(ground_truth)
        
        gt_matched = [False] * len(ground_truth)
        tp = 0
        
        for det in detections:
            det_bbox = det.get('bbox', [0, 0, 0, 0])
            best_iou = 0
            best_idx = -1
            
            for gt_idx, gt in enumerate(ground_truth):
                if gt_matched[gt_idx]:
                    continue
                gt_bbox = gt.get('bbox', [0, 0, 0, 0])
                iou = calculate_iou(det_bbox, gt_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx
            
            if best_iou >= iou_threshold and best_idx >= 0:
                tp += 1
                gt_matched[best_idx] = True
        
        fp = len(detections) - tp
        fn = sum(1 for m in gt_matched if not m)
        
        return tp, fp, fn


def run_hybrid_evaluation(
    input_dir: str = "data/images",
    output_dir: str = "data/pipeline_output",
    max_images: Optional[int] = None
):
    """Convenience function to run hybrid evaluation"""
    evaluator = HybridEvaluator(output_dir)
    return evaluator.run_evaluation(input_dir, max_images)


if __name__ == "__main__":
    results = run_hybrid_evaluation(
        input_dir="data/images",
        output_dir="data/pipeline_output"
    )
