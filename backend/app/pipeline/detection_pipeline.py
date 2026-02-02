"""
Complete Detection Pipeline
Preprocessing → Masking → Ground Truth → Model Detection

This pipeline prepares images for obstacle detection by:
1. Preprocessing: CLAHE, shadow removal, noise reduction
2. Grounding: Generate pseudo ground truth masks
3. Detection: Run SAMGeo model for obstacle segmentation
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import cv2


@dataclass
class PipelineConfig:
    """Pipeline configuration"""
    # Input/Output paths
    input_dir: str = "data/images"
    output_dir: str = "data/pipeline_output"
    
    # Preprocessing settings
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    
    apply_shadow_removal: bool = True
    shadow_dilation_iter: int = 2
    
    apply_noise_reduction: bool = True
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75
    bilateral_sigma_space: float = 75
    
    # Masking settings
    generate_edge_mask: bool = True
    canny_low: int = 50
    canny_high: int = 150
    
    generate_vegetation_mask: bool = True
    vegetation_threshold: int = 20
    
    generate_obstacle_mask: bool = True
    
    # Detection prompts for SAMGeo
    detection_prompts: List[str] = field(default_factory=lambda: [
        "tree", "building", "vehicle", "pole", 
        "tower", "obstacle", "structure"
    ])
    
    # Model settings
    confidence_threshold: float = 0.5
    use_gpu: bool = True


class ImagePreprocessor:
    """Image preprocessing for obstacle detection"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE for contrast enhancement"""
        if len(image.shape) == 2:
            clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=self.config.clahe_grid_size
            )
            return clahe.apply(image)
        
        # For color images, apply to L channel in LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size
        )
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def remove_shadows(self, image: np.ndarray) -> np.ndarray:
        """Remove shadows using morphological operations"""
        if len(image.shape) == 2:
            return image
        
        # Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Detect shadow regions (low L values)
        shadow_mask = l < 50
        
        # Dilate shadow mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        shadow_mask = cv2.dilate(
            shadow_mask.astype(np.uint8), 
            kernel, 
            iterations=self.config.shadow_dilation_iter
        )
        
        # Enhance shadow regions
        l_enhanced = l.copy()
        mean_l = np.mean(l[~shadow_mask.astype(bool)])
        l_enhanced[shadow_mask.astype(bool)] = np.clip(
            l[shadow_mask.astype(bool)] * 1.5, 0, 255
        ).astype(np.uint8)
        
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    def reduce_noise(self, image: np.ndarray) -> np.ndarray:
        """Apply bilateral filter for noise reduction"""
        return cv2.bilateralFilter(
            image,
            self.config.bilateral_d,
            self.config.bilateral_sigma_color,
            self.config.bilateral_sigma_space
        )
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Apply full preprocessing pipeline"""
        result = image.copy()
        
        if self.config.apply_clahe:
            result = self.apply_clahe(result)
        
        if self.config.apply_shadow_removal:
            result = self.remove_shadows(result)
        
        if self.config.apply_noise_reduction:
            result = self.reduce_noise(result)
        
        return result


class MaskGenerator:
    """Generate ground truth masks for training/validation"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
    
    def generate_edge_mask(self, image: np.ndarray) -> np.ndarray:
        """Generate edge-based mask using Canny"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(
            blurred, 
            self.config.canny_low, 
            self.config.canny_high
        )
        
        # Dilate edges to create mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.dilate(edges, kernel, iterations=2)
        
        return mask
    
    def generate_vegetation_mask(self, image: np.ndarray) -> np.ndarray:
        """Generate vegetation mask using color analysis"""
        if len(image.shape) == 2:
            return np.zeros_like(image)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Green vegetation range
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask
    
    def generate_obstacle_mask(self, image: np.ndarray) -> np.ndarray:
        """Generate potential obstacle mask using multiple features"""
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # 2. Threshold for dark objects (potential structures)
        _, dark_mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        
        # 3. Threshold for bright objects (potential structures)
        _, bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        # Combine masks
        combined = cv2.bitwise_or(edges, dark_mask)
        combined = cv2.bitwise_or(combined, bright_mask)
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        
        return combined
    
    def generate_all_masks(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate all masks for an image"""
        masks = {}
        
        if self.config.generate_edge_mask:
            masks['edge'] = self.generate_edge_mask(image)
        
        if self.config.generate_vegetation_mask:
            masks['vegetation'] = self.generate_vegetation_mask(image)
        
        if self.config.generate_obstacle_mask:
            masks['obstacle'] = self.generate_obstacle_mask(image)
        
        # Combined mask
        if masks:
            combined = np.zeros_like(list(masks.values())[0])
            for mask in masks.values():
                combined = cv2.bitwise_or(combined, mask)
            masks['combined'] = combined
        
        return masks


class GroundTruthGenerator:
    """Generate pseudo ground truth for model training"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.mask_generator = MaskGenerator(config)
    
    def generate_bounding_boxes(self, mask: np.ndarray) -> List[Dict[str, Any]]:
        """Extract bounding boxes from mask"""
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        boxes = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 100:  # Filter small noise
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append({
                'id': i,
                'bbox': [x, y, w, h],
                'area': area,
                'centroid': [x + w // 2, y + h // 2]
            })
        
        return boxes
    
    def generate_segmentation(self, mask: np.ndarray) -> List[List[int]]:
        """Extract polygon segmentation from mask"""
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        segmentations = []
        for contour in contours:
            if cv2.contourArea(contour) < 100:
                continue
            
            # Simplify contour
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Flatten to list
            seg = approx.flatten().tolist()
            if len(seg) >= 6:  # At least 3 points
                segmentations.append(seg)
        
        return segmentations
    
    def generate_ground_truth(
        self, 
        image: np.ndarray, 
        image_name: str
    ) -> Dict[str, Any]:
        """Generate complete ground truth annotation"""
        masks = self.mask_generator.generate_all_masks(image)
        
        h, w = image.shape[:2]
        
        ground_truth = {
            'image': image_name,
            'width': w,
            'height': h,
            'annotations': []
        }
        
        # Generate annotations from obstacle mask
        if 'obstacle' in masks:
            boxes = self.generate_bounding_boxes(masks['obstacle'])
            segments = self.generate_segmentation(masks['obstacle'])
            
            for i, box in enumerate(boxes):
                annotation = {
                    'id': i,
                    'category': 'obstacle',
                    'bbox': box['bbox'],
                    'area': box['area'],
                    'centroid': box['centroid'],
                    'confidence': 1.0  # Pseudo ground truth
                }
                if i < len(segments):
                    annotation['segmentation'] = segments[i]
                ground_truth['annotations'].append(annotation)
        
        return ground_truth


class DetectionModel:
    """Detection model wrapper (SAMGeo-compatible interface)"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.model_loaded = False
    
    def load_model(self):
        """Load SAMGeo model"""
        try:
            from segment_geospatial import SamGeo
            
            self.model = SamGeo(
                model_type="vit_h",
                checkpoint="sam_vit_h_4b8939.pth",
                automatic=False
            )
            self.model_loaded = True
            print("✓ SAMGeo model loaded successfully")
            
        except ImportError:
            print("⚠ SAMGeo not available, using fallback detection")
            self.model_loaded = False
        except Exception as e:
            print(f"⚠ Could not load SAMGeo: {e}")
            self.model_loaded = False
    
    def detect(
        self, 
        image: np.ndarray, 
        prompts: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run detection on image"""
        prompts = prompts or self.config.detection_prompts
        
        if self.model_loaded and self.model is not None:
            return self._detect_with_samgeo(image, prompts)
        else:
            return self._detect_fallback(image)
    
    def _detect_with_samgeo(
        self, 
        image: np.ndarray, 
        prompts: List[str]
    ) -> Dict[str, Any]:
        """Detection using SAMGeo"""
        # Save temp image for SAMGeo
        temp_path = Path("temp_detection.png")
        cv2.imwrite(str(temp_path), image)
        
        try:
            self.model.set_image(str(temp_path))
            
            results = {
                'detections': [],
                'masks': [],
                'model': 'SAMGeo'
            }
            
            for prompt in prompts:
                try:
                    masks = self.model.predict(
                        text_prompt=prompt,
                        box_threshold=self.config.confidence_threshold,
                        text_threshold=self.config.confidence_threshold
                    )
                    
                    if masks is not None:
                        results['detections'].append({
                            'prompt': prompt,
                            'mask_count': len(masks) if hasattr(masks, '__len__') else 1
                        })
                except Exception as e:
                    print(f"  Warning: Prompt '{prompt}' failed: {e}")
            
            return results
            
        finally:
            if temp_path.exists():
                temp_path.unlink()
    
    def _detect_fallback(self, image: np.ndarray) -> Dict[str, Any]:
        """Fallback detection using classical CV"""
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        detections = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 100:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate confidence based on contour properties
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            
            detections.append({
                'id': i,
                'bbox': [int(x), int(y), int(w), int(h)],
                'area': float(area),
                'confidence': min(0.9, 0.5 + circularity * 0.4),
                'category': 'obstacle'
            })
        
        return {
            'detections': detections,
            'model': 'fallback_cv',
            'total_detections': len(detections)
        }


class DetectionPipeline:
    """Complete detection pipeline"""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.preprocessor = ImagePreprocessor(self.config)
        self.mask_generator = MaskGenerator(self.config)
        self.gt_generator = GroundTruthGenerator(self.config)
        self.detector = DetectionModel(self.config)
        
        # Setup output directories
        self.output_dir = Path(self.config.output_dir)
        self.preprocessed_dir = self.output_dir / "preprocessed"
        self.masks_dir = self.output_dir / "masks"
        self.ground_truth_dir = self.output_dir / "ground_truth"
        self.detections_dir = self.output_dir / "detections"
        self.visualizations_dir = self.output_dir / "visualizations"
        
        for d in [self.preprocessed_dir, self.masks_dir, 
                  self.ground_truth_dir, self.detections_dir,
                  self.visualizations_dir]:
            d.mkdir(parents=True, exist_ok=True)
    
    def process_single_image(
        self, 
        image_path: Path,
        run_detection: bool = True
    ) -> Dict[str, Any]:
        """Process a single image through the pipeline"""
        image_name = image_path.stem
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            return {'error': f'Could not load {image_path}'}
        
        result = {
            'image': str(image_path),
            'image_name': image_name,
            'original_shape': image.shape,
            'stages': {}
        }
        
        # Stage 1: Preprocessing
        preprocessed = self.preprocessor.preprocess(image)
        preprocessed_path = self.preprocessed_dir / f"{image_name}_preprocessed.png"
        cv2.imwrite(str(preprocessed_path), preprocessed)
        result['stages']['preprocessing'] = {
            'output': str(preprocessed_path),
            'clahe': self.config.apply_clahe,
            'shadow_removal': self.config.apply_shadow_removal,
            'noise_reduction': self.config.apply_noise_reduction
        }
        
        # Stage 2: Mask Generation
        masks = self.mask_generator.generate_all_masks(preprocessed)
        mask_paths = {}
        for mask_name, mask in masks.items():
            mask_path = self.masks_dir / f"{image_name}_{mask_name}_mask.png"
            cv2.imwrite(str(mask_path), mask)
            mask_paths[mask_name] = str(mask_path)
        result['stages']['masks'] = mask_paths
        
        # Stage 3: Ground Truth Generation
        ground_truth = self.gt_generator.generate_ground_truth(
            preprocessed, image_name
        )
        gt_path = self.ground_truth_dir / f"{image_name}_gt.json"
        with open(gt_path, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        result['stages']['ground_truth'] = {
            'output': str(gt_path),
            'annotation_count': len(ground_truth['annotations'])
        }
        
        # Stage 4: Detection
        if run_detection:
            detections = self.detector.detect(preprocessed)
            det_path = self.detections_dir / f"{image_name}_detections.json"
            with open(det_path, 'w') as f:
                json.dump(detections, f, indent=2, default=str)
            result['stages']['detection'] = {
                'output': str(det_path),
                'model': detections.get('model', 'unknown'),
                'detection_count': len(detections.get('detections', []))
            }
        
        # Stage 5: Visualization
        vis_path = self._create_visualization(
            image, preprocessed, masks, ground_truth, image_name
        )
        result['stages']['visualization'] = str(vis_path)
        
        return result
    
    def _create_visualization(
        self,
        original: np.ndarray,
        preprocessed: np.ndarray,
        masks: Dict[str, np.ndarray],
        ground_truth: Dict[str, Any],
        image_name: str
    ) -> Path:
        """Create visualization of pipeline stages"""
        h, w = original.shape[:2]
        
        # Create canvas for visualization
        canvas_h = h * 2
        canvas_w = w * 3
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        
        # Row 1: Original, Preprocessed, Combined Mask
        canvas[0:h, 0:w] = original
        canvas[0:h, w:2*w] = preprocessed
        
        if 'combined' in masks:
            mask_vis = cv2.cvtColor(masks['combined'], cv2.COLOR_GRAY2BGR)
            canvas[0:h, 2*w:3*w] = mask_vis
        
        # Row 2: Edge, Vegetation, Obstacle masks
        if 'edge' in masks:
            mask_vis = cv2.cvtColor(masks['edge'], cv2.COLOR_GRAY2BGR)
            canvas[h:2*h, 0:w] = mask_vis
        
        if 'vegetation' in masks:
            mask_vis = cv2.cvtColor(masks['vegetation'], cv2.COLOR_GRAY2BGR)
            canvas[h:2*h, w:2*w] = mask_vis
        
        if 'obstacle' in masks:
            mask_vis = cv2.cvtColor(masks['obstacle'], cv2.COLOR_GRAY2BGR)
            canvas[h:2*h, 2*w:3*w] = mask_vis
        
        # Draw bounding boxes on preprocessed copy
        annotated = preprocessed.copy()
        for ann in ground_truth.get('annotations', []):
            x, y, bw, bh = ann['bbox']
            cv2.rectangle(annotated, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        labels = [
            (10, 30, "Original"),
            (w + 10, 30, "Preprocessed"),
            (2*w + 10, 30, "Combined Mask"),
            (10, h + 30, "Edge Mask"),
            (w + 10, h + 30, "Vegetation Mask"),
            (2*w + 10, h + 30, "Obstacle Mask")
        ]
        for x, y, text in labels:
            cv2.putText(canvas, text, (x, y), font, 0.7, (255, 255, 255), 2)
        
        vis_path = self.visualizations_dir / f"{image_name}_pipeline.png"
        cv2.imwrite(str(vis_path), canvas)
        
        return vis_path
    
    def run(
        self, 
        input_dir: Optional[str] = None,
        run_detection: bool = True,
        max_images: Optional[int] = None
    ) -> Dict[str, Any]:
        """Run pipeline on all images in directory"""
        input_path = Path(input_dir or self.config.input_dir)
        
        if not input_path.exists():
            return {'error': f'Input directory not found: {input_path}'}
        
        # Find images
        image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
        images = [
            f for f in input_path.iterdir()
            if f.suffix.lower() in image_extensions
        ]
        
        if max_images:
            images = images[:max_images]
        
        print(f"\n{'='*60}")
        print(f"DETECTION PIPELINE")
        print(f"{'='*60}")
        print(f"Input: {input_path}")
        print(f"Output: {self.output_dir}")
        print(f"Images: {len(images)}")
        print(f"Detection: {'Enabled' if run_detection else 'Disabled'}")
        print(f"{'='*60}\n")
        
        # Load detection model if needed
        if run_detection:
            print("Loading detection model...")
            self.detector.load_model()
            print()
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'config': {
                'input_dir': str(input_path),
                'output_dir': str(self.output_dir),
                'total_images': len(images)
            },
            'images': []
        }
        
        for i, image_path in enumerate(images, 1):
            print(f"[{i}/{len(images)}] Processing: {image_path.name}")
            
            try:
                result = self.process_single_image(image_path, run_detection)
                results['images'].append(result)
                
                gt_count = result.get('stages', {}).get('ground_truth', {}).get('annotation_count', 0)
                det_count = result.get('stages', {}).get('detection', {}).get('detection_count', 0)
                print(f"         → GT annotations: {gt_count}, Detections: {det_count}")
                
            except Exception as e:
                print(f"         → Error: {e}")
                results['images'].append({
                    'image': str(image_path),
                    'error': str(e)
                })
        
        # Save summary
        summary_path = self.output_dir / "pipeline_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print summary
        successful = sum(1 for r in results['images'] if 'error' not in r)
        total_annotations = sum(
            r.get('stages', {}).get('ground_truth', {}).get('annotation_count', 0)
            for r in results['images']
        )
        total_detections = sum(
            r.get('stages', {}).get('detection', {}).get('detection_count', 0)
            for r in results['images']
        )
        
        print(f"\n{'='*60}")
        print(f"PIPELINE COMPLETE")
        print(f"{'='*60}")
        print(f"✓ Processed: {successful}/{len(images)} images")
        print(f"✓ GT Annotations: {total_annotations}")
        print(f"✓ Detections: {total_detections}")
        print(f"✓ Output: {self.output_dir}")
        print(f"{'='*60}\n")
        
        return results


def run_pipeline(
    input_dir: str = "data/images",
    output_dir: str = "data/pipeline_output",
    run_detection: bool = True,
    max_images: Optional[int] = None
):
    """Convenience function to run the pipeline"""
    config = PipelineConfig(
        input_dir=input_dir,
        output_dir=output_dir
    )
    
    pipeline = DetectionPipeline(config)
    return pipeline.run(
        input_dir=input_dir,
        run_detection=run_detection,
        max_images=max_images
    )


if __name__ == "__main__":
    # Run pipeline
    results = run_pipeline(
        input_dir="data/images",
        output_dir="data/pipeline_output",
        run_detection=True
    )
