"""
Multi-Model Detection Pipeline with Evaluation
Runs SAMGeo, YOLO-style, and Classical CV detection with confusion matrix comparison
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import cv2

# Import evaluation
from backend.app.pipeline.evaluation import (
    ConfusionMatrix, 
    ModelEvaluator, 
    print_confusion_matrix_report,
    compare_models,
    match_detections_to_ground_truth
)


@dataclass
class ModelConfig:
    """Configuration for each detection model"""
    name: str
    enabled: bool = True
    confidence_threshold: float = 0.5


class MultiModelDetector:
    """Run multiple detection models for comparison"""
    
    def __init__(self, output_dir: str = "data/pipeline_output"):
        self.output_dir = Path(output_dir)
        self.models = {}
        self.results = {}
        
    def load_models(self):
        """Load all available detection models"""
        print("\n" + "=" * 60)
        print("LOADING DETECTION MODELS")
        print("=" * 60)
        
        # 1. SAMGeo Model
        try:
            from segment_geospatial import SamGeo
            print("✓ SAMGeo available")
            self.models['samgeo'] = {
                'type': 'samgeo',
                'available': True,
                'instance': None  # Will initialize per-image
            }
        except ImportError as e:
            print(f"✗ SAMGeo not available: {e}")
            self.models['samgeo'] = {'type': 'samgeo', 'available': False}
        
        # 2. LangSAM Model (text-prompted SAM)
        try:
            from lang_sam import LangSAM
            print("✓ LangSAM available")
            self.models['langsam'] = {
                'type': 'langsam', 
                'available': True,
                'instance': None
            }
        except ImportError:
            print("✗ LangSAM not available")
            self.models['langsam'] = {'type': 'langsam', 'available': False}
        
        # 3. Ultralytics YOLO
        try:
            from ultralytics import YOLO
            print("✓ YOLO (Ultralytics) available")
            self.models['yolo'] = {
                'type': 'yolo',
                'available': True,
                'instance': None
            }
        except ImportError:
            print("✗ YOLO not available")
            self.models['yolo'] = {'type': 'yolo', 'available': False}
        
        # 4. Classical CV (always available)
        print("✓ Classical CV available")
        self.models['classical_cv'] = {
            'type': 'classical_cv',
            'available': True,
            'instance': None
        }
        
        # 5. Edge-based detection
        print("✓ Edge Detection available")
        self.models['edge_detection'] = {
            'type': 'edge_detection',
            'available': True,
            'instance': None
        }
        
        # 6. Contour-based detection
        print("✓ Contour Detection available")
        self.models['contour_detection'] = {
            'type': 'contour_detection',
            'available': True,
            'instance': None
        }
        
        available = sum(1 for m in self.models.values() if m['available'])
        print(f"\nTotal models available: {available}/{len(self.models)}")
        print("=" * 60)
    
    def detect_samgeo(self, image: np.ndarray, prompts: List[str]) -> List[Dict]:
        """Detection using SAMGeo"""
        detections = []
        
        try:
            from segment_geospatial import SamGeo
            
            # Save temp image
            temp_path = Path("temp_samgeo.png")
            cv2.imwrite(str(temp_path), image)
            
            # Initialize model
            sam = SamGeo(
                model_type="vit_h",
                automatic=True
            )
            
            # Generate all masks
            sam.generate(str(temp_path), output="temp_masks.tif")
            
            # Get masks as shapes
            masks = sam.masks
            if masks is not None:
                for i, mask in enumerate(masks):
                    # Find bounding box from mask
                    if isinstance(mask, np.ndarray):
                        coords = np.where(mask > 0)
                        if len(coords[0]) > 0:
                            y_min, y_max = coords[0].min(), coords[0].max()
                            x_min, x_max = coords[1].min(), coords[1].max()
                            detections.append({
                                'id': i,
                                'bbox': [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)],
                                'area': float(np.sum(mask > 0)),
                                'confidence': 0.8,
                                'category': 'segment'
                            })
            
            # Cleanup
            temp_path.unlink(missing_ok=True)
            Path("temp_masks.tif").unlink(missing_ok=True)
            
        except Exception as e:
            print(f"    SAMGeo error: {e}")
        
        return detections
    
    def detect_langsam(self, image: np.ndarray, prompts: List[str]) -> List[Dict]:
        """Detection using LangSAM"""
        detections = []
        
        try:
            from lang_sam import LangSAM
            from PIL import Image
            
            # Convert to PIL
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            pil_image = Image.fromarray(image_rgb)
            
            model = LangSAM()
            
            for prompt in prompts[:3]:  # Limit prompts for speed
                try:
                    masks, boxes, phrases, logits = model.predict(pil_image, prompt)
                    
                    for i, (box, logit) in enumerate(zip(boxes, logits)):
                        x1, y1, x2, y2 = box.tolist()
                        detections.append({
                            'id': len(detections),
                            'bbox': [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                            'confidence': float(logit),
                            'category': prompt
                        })
                except:
                    pass
                    
        except Exception as e:
            print(f"    LangSAM error: {e}")
        
        return detections
    
    def detect_yolo(self, image: np.ndarray) -> List[Dict]:
        """Detection using YOLO"""
        detections = []
        
        try:
            from ultralytics import YOLO
            
            # Use YOLOv8 nano for speed
            model = YOLO('yolov8n.pt')
            
            results = model(image, verbose=False)
            
            for result in results:
                boxes = result.boxes
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append({
                        'id': i,
                        'bbox': [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                        'confidence': float(box.conf[0]),
                        'category': result.names[int(box.cls[0])]
                    })
                    
        except Exception as e:
            print(f"    YOLO error: {e}")
        
        return detections
    
    def detect_classical_cv(self, image: np.ndarray) -> List[Dict]:
        """Classical CV detection using multiple features"""
        detections = []
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 1. Adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # 2. Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # 3. Find contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 200:  # Filter noise
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate confidence based on contour properties
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            aspect_ratio = min(w, h) / max(w, h) if max(w, h) > 0 else 0
            
            confidence = 0.5 + circularity * 0.25 + aspect_ratio * 0.25
            
            detections.append({
                'id': i,
                'bbox': [int(x), int(y), int(w), int(h)],
                'area': float(area),
                'confidence': min(0.95, confidence),
                'category': 'obstacle'
            })
        
        return detections
    
    def detect_edge(self, image: np.ndarray) -> List[Dict]:
        """Edge-based detection"""
        detections = []
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Multi-scale edge detection
        edges1 = cv2.Canny(gray, 30, 100)
        edges2 = cv2.Canny(gray, 50, 150)
        edges3 = cv2.Canny(gray, 100, 200)
        
        # Combine edges
        edges = cv2.bitwise_or(edges1, edges2)
        edges = cv2.bitwise_or(edges, edges3)
        
        # Dilate to connect nearby edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 150:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            detections.append({
                'id': i,
                'bbox': [int(x), int(y), int(w), int(h)],
                'area': float(area),
                'confidence': 0.6,
                'category': 'edge_object'
            })
        
        return detections
    
    def detect_contour(self, image: np.ndarray) -> List[Dict]:
        """Advanced contour-based detection"""
        detections = []
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply bilateral filter
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Multiple threshold levels
        for thresh_val in [50, 100, 150, 200]:
            _, thresh = cv2.threshold(
                filtered, thresh_val, 255, cv2.THRESH_BINARY
            )
            
            contours, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 300 or area > gray.size * 0.5:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check if similar detection exists
                is_duplicate = False
                for det in detections:
                    dx = abs(det['bbox'][0] - x)
                    dy = abs(det['bbox'][1] - y)
                    if dx < 20 and dy < 20:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    detections.append({
                        'id': len(detections),
                        'bbox': [int(x), int(y), int(w), int(h)],
                        'area': float(area),
                        'confidence': 0.65,
                        'category': 'contour_object'
                    })
        
        return detections
    
    def run_all_models(
        self,
        input_dir: str = "data/images",
        max_images: Optional[int] = None,
        prompts: List[str] = None
    ) -> Dict[str, Any]:
        """Run all available models on dataset"""
        
        prompts = prompts or ["tree", "building", "obstacle", "structure"]
        input_path = Path(input_dir)
        
        # Find images
        image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
        images = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
        
        if max_images:
            images = images[:max_images]
        
        print(f"\n{'=' * 60}")
        print("MULTI-MODEL DETECTION")
        print(f"{'=' * 60}")
        print(f"Images: {len(images)}")
        print(f"Models: {[k for k, v in self.models.items() if v['available']]}")
        print(f"{'=' * 60}\n")
        
        # Initialize results storage
        model_detections = {
            name: {'detections_dir': self.output_dir / f"detections_{name}"}
            for name, info in self.models.items() if info['available']
        }
        
        # Create output directories
        for name, data in model_detections.items():
            data['detections_dir'].mkdir(parents=True, exist_ok=True)
        
        # Process each image
        for i, image_path in enumerate(images, 1):
            print(f"[{i}/{len(images)}] {image_path.name}")
            
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            
            image_name = image_path.stem
            
            # Run each model
            for model_name, model_info in self.models.items():
                if not model_info['available']:
                    continue
                
                try:
                    if model_name == 'samgeo':
                        dets = self.detect_samgeo(image, prompts)
                    elif model_name == 'langsam':
                        dets = self.detect_langsam(image, prompts)
                    elif model_name == 'yolo':
                        dets = self.detect_yolo(image)
                    elif model_name == 'classical_cv':
                        dets = self.detect_classical_cv(image)
                    elif model_name == 'edge_detection':
                        dets = self.detect_edge(image)
                    elif model_name == 'contour_detection':
                        dets = self.detect_contour(image)
                    else:
                        dets = []
                    
                    # Save detections
                    det_path = model_detections[model_name]['detections_dir'] / f"{image_name}_detections.json"
                    with open(det_path, 'w') as f:
                        json.dump({'detections': dets, 'model': model_name}, f, indent=2)
                    
                    print(f"    {model_name}: {len(dets)} detections")
                    
                except Exception as e:
                    print(f"    {model_name}: Error - {e}")
        
        return model_detections


def run_evaluation_pipeline(
    input_dir: str = "data/images",
    output_dir: str = "data/pipeline_output",
    max_images: Optional[int] = None
):
    """Run complete evaluation pipeline"""
    
    output_path = Path(output_dir)
    gt_dir = output_path / "ground_truth"
    
    # Check if ground truth exists
    if not gt_dir.exists() or not list(gt_dir.glob("*.json")):
        print("Ground truth not found. Running preprocessing pipeline first...")
        from backend.app.pipeline import run_pipeline
        run_pipeline(input_dir=input_dir, output_dir=output_dir, run_detection=False)
    
    # Initialize multi-model detector
    detector = MultiModelDetector(output_dir)
    detector.load_models()
    
    # Run all models
    model_dirs = detector.run_all_models(input_dir=input_dir, max_images=max_images)
    
    # Evaluate each model
    print("\n" + "=" * 60)
    print("EVALUATING MODELS")
    print("=" * 60)
    
    evaluator = ModelEvaluator(iou_threshold=0.5)
    all_results = []
    
    for model_name, model_data in model_dirs.items():
        print(f"\nEvaluating: {model_name}")
        
        results = evaluator.evaluate_dataset(
            detections_dir=model_data['detections_dir'],
            ground_truth_dir=gt_dir,
            model_name=model_name
        )
        
        all_results.append(results)
        print_confusion_matrix_report(results)
    
    # Compare all models
    if len(all_results) > 1:
        compare_models(all_results)
    
    # Save evaluation results
    eval_path = output_path / "evaluation_results.json"
    with open(eval_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Evaluation results saved to: {eval_path}")
    
    return all_results


if __name__ == "__main__":
    results = run_evaluation_pipeline(
        input_dir="data/images",
        output_dir="data/pipeline_output",
        max_images=None
    )
