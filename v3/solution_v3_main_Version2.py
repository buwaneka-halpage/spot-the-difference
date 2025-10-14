"""
Solution Version 3: Spot the Difference - Competition Ready
Author: Solution V3
Date: 2025-10-13

Directory Structure:
- data/train.csv (training labels)
- data/test.csv (test image IDs)
- data/data/{img_id}_1.png (first image)
- data/data/{img_id}_2.png (second image)
- submission_v3.csv (output)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import cv2
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
import warnings
import os
from pathlib import Path
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    # Paths
    data_dir: str = "data/data"
    train_csv: str = "data/train.csv"
    test_csv: str = "data/test.csv"
    output_csv: str = "submission_v3.csv"
    
    # Image format
    img_extension: str = ".png"
    
    # Model parameters
    detection_confidence: float = 0.35
    feature_similarity_threshold: float = 0.70
    iou_threshold: float = 0.45
    position_change_threshold: float = 0.15
    
    # Alignment parameters
    alignment_enabled: bool = True
    ransac_reproj_threshold: float = 5.0
    min_match_count: int = 10
    
    # Inpainting detection
    entropy_threshold: float = 4.5
    texture_threshold: float = 15.0
    
    # Processing
    batch_size: int = 1
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Competition-specific vocabulary
    custom_vocabulary: Set[str] = None
    
    def __post_init__(self):
        """Initialize custom vocabulary"""
        self.custom_vocabulary = {
            # People
            'animal', 'baby', 'boy', 'child', 'couple', 'crowd', 'dog', 'female', 
            'gentleman', 'girl', 'group', 'guy', 'head', 'human', 'individual', 
            'kid', 'lady', 'man', 'people', 'pedestrian', 'person', 'runner', 
            'student', 'trio', 'worker', 'woman',
            # Vehicles
            'bicycle', 'bicyclist', 'bike', 'bus', 'car', 'cart', 'coach', 
            'cyclist', 'driver', 'dump', 'jeep', 'motorcycle', 'motorcyclist', 
            'pickup', 'scooter', 'sedan', 'skateboarder', 'stroller', 'suv', 
            'traffic', 'truck', 'trolley', 'van', 'vehicle', 'wagon',
            # Objects
            'bag', 'baggage', 'box', 'can', 'case', 'chair', 'cone', 'container', 
            'dolly', 'gate', 'item', 'ladder', 'luggage', 'object', 'personal', 
            'pole', 'post', 'shadow', 'shed', 'sign', 'umbrella', 'vest', 'window'
        }

config = Config()

# ============================================================================
# VOCABULARY MAPPER
# ============================================================================

class VocabularyMapper:
    """Map COCO classes to competition vocabulary"""
    
    def __init__(self, config: Config):
        self.config = config
        self.coco_to_custom = self._create_mapping()
    
    def _create_mapping(self) -> Dict[str, str]:
        """Create mapping from COCO classes to custom vocabulary"""
        mapping = {
            # People mappings
            'person': 'person',
            # Vehicle mappings
            'bicycle': 'bicycle',
            'car': 'car',
            'motorcycle': 'motorcycle',
            'airplane': 'vehicle',
            'bus': 'bus',
            'train': 'vehicle',
            'truck': 'truck',
            'boat': 'vehicle',
            # Object mappings
            'traffic light': 'sign',
            'fire hydrant': 'object',
            'stop sign': 'sign',
            'parking meter': 'object',
            'bench': 'chair',
            'bird': 'animal',
            'cat': 'animal',
            'dog': 'dog',
            'horse': 'animal',
            'sheep': 'animal',
            'cow': 'animal',
            'elephant': 'animal',
            'bear': 'animal',
            'zebra': 'animal',
            'giraffe': 'animal',
            'backpack': 'bag',
            'umbrella': 'umbrella',
            'handbag': 'bag',
            'tie': 'object',
            'suitcase': 'luggage',
            'sports ball': 'object',
            'skateboard': 'object',
            'surfboard': 'object',
            'bottle': 'object',
            'cup': 'object',
            'chair': 'chair',
            'couch': 'chair',
            'potted plant': 'object',
            'bed': 'object',
            'dining table': 'object',
            'toilet': 'object',
            'tv': 'object',
            'laptop': 'object',
            'cell phone': 'object',
            'book': 'object',
            'clock': 'object',
            'vase': 'object',
            'scissors': 'object',
            'teddy bear': 'object',
        }
        return mapping
    
    def map_class(self, coco_class: str) -> str:
        """Map COCO class to custom vocabulary"""
        return self.coco_to_custom.get(coco_class, 'object')

# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================

class ImageAligner:
    """Align image pairs to handle viewpoint variations"""
    
    def __init__(self, config: Config):
        self.config = config
        self.sift = cv2.SIFT_create(nfeatures=2000)
    
    def align_images(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Align img2 to img1 using SIFT feature matching"""
        if not self.config.alignment_enabled:
            return img1, img2
        
        try:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            
            kp1, des1 = self.sift.detectAndCompute(gray1, None)
            kp2, des2 = self.sift.detectAndCompute(gray2, None)
            
            if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
                return img1, img2
            
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            
            matches = flann.knnMatch(des1, des2, k=2)
            
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)
            
            if len(good_matches) < self.config.min_match_count:
                return img1, img2
            
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 
                                        self.config.ransac_reproj_threshold)
            
            if M is None:
                return img1, img2
            
            h, w = img1.shape[:2]
            img2_aligned = cv2.warpPerspective(img2, M, (w, h))
            
            return img1, img2_aligned
        except Exception as e:
            print(f"Alignment failed: {e}")
            return img1, img2
    
    def normalize_lighting(self, img: np.ndarray) -> np.ndarray:
        """Apply CLAHE for lighting normalization"""
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        except:
            return img
    
    def preprocess(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Full preprocessing pipeline"""
        # Normalize lighting
        img1 = self.normalize_lighting(img1)
        img2 = self.normalize_lighting(img2)
        
        # Align
        img1, img2 = self.align_images(img1, img2)
        
        return img1, img2

# ============================================================================
# OBJECT DETECTION
# ============================================================================

class ObjectDetector:
    """Detect objects using Faster R-CNN"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        self.vocab_mapper = VocabularyMapper(config)
        
        # Load pre-trained Faster R-CNN
        self.detector = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        self.detector.to(self.device)
        self.detector.eval()
        
        self.class_names = self._load_coco_names()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
        ])
    
    def _load_coco_names(self) -> List[str]:
        """Load COCO dataset class names"""
        return [
            '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
            'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
            'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
            'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
            'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
            'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
            'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
            'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
            'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
            'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
    
    def detect(self, img: np.ndarray) -> List[Dict]:
        """Detect objects in image"""
        try:
            img_tensor = self.transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            img_tensor = img_tensor.to(self.device)
            
            with torch.no_grad():
                predictions = self.detector([img_tensor])[0]
            
            detections = []
            boxes = predictions['boxes'].cpu().numpy()
            labels = predictions['labels'].cpu().numpy()
            scores = predictions['scores'].cpu().numpy()
            
            for box, label, score in zip(boxes, labels, scores):
                if score >= self.config.detection_confidence:
                    coco_class = self.class_names[label]
                    custom_class = self.vocab_mapper.map_class(coco_class)
                    
                    detections.append({
                        'bbox': box.tolist(),
                        'class_name': custom_class,
                        'confidence': float(score),
                        'class_id': int(label)
                    })
            
            return detections
        except Exception as e:
            print(f"Detection failed: {e}")
            return []

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

class FeatureExtractor(nn.Module):
    """Extract semantic features for object comparison"""
    
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.features.eval()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_roi_feature(self, img: np.ndarray, bbox: List[float]) -> torch.Tensor:
        """Extract feature vector from bounding box region"""
        try:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
            
            if x2 <= x1 or y2 <= y1:
                return torch.zeros(2048)
            
            roi = img[y1:y2, x1:x2]
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_tensor = self.transform(roi_rgb).unsqueeze(0)
            
            with torch.no_grad():
                feature = self.features(roi_tensor)
            
            return feature.squeeze().cpu()
        except:
            return torch.zeros(2048)
    
    def compute_similarity(self, feat1: torch.Tensor, feat2: torch.Tensor) -> float:
        """Compute cosine similarity between features"""
        return F.cosine_similarity(feat1.unsqueeze(0), feat2.unsqueeze(0)).item()

# ============================================================================
# CHANGE DETECTION ENGINE
# ============================================================================

class ChangeDetectionEngine:
    """Detect and classify changes between image pairs"""
    
    def __init__(self, config: Config):
        self.config = config
        self.feature_extractor = FeatureExtractor()
    
    def compute_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Compute Intersection over Union"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def compute_position_shift(self, bbox1: List[float], bbox2: List[float], img_shape: Tuple) -> float:
        """Compute normalized position shift"""
        h, w = img_shape[:2]
        
        cx1, cy1 = (bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2
        cx2, cy2 = (bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2
        
        dx = abs(cx1 - cx2) / w
        dy = abs(cy1 - cy2) / h
        
        return max(dx, dy)
    
    def match_objects(self, img1: np.ndarray, img2: np.ndarray,
                     dets1: List[Dict], dets2: List[Dict]) -> Dict[str, List[str]]:
        """Match objects and classify changes"""
        matched_idx2 = set()
        removed_objs = []
        changed_objs = []
        
        # Match objects from img1 to img2
        for det1 in dets1:
            best_match = None
            best_score = 0
            best_idx = -1
            
            feat1 = self.feature_extractor.extract_roi_feature(img1, det1['bbox'])
            
            for idx2, det2 in enumerate(dets2):
                if idx2 in matched_idx2:
                    continue
                
                # Must be same class
                if det1['class_name'] != det2['class_name']:
                    continue
                
                # Compute IoU and feature similarity
                iou = self.compute_iou(det1['bbox'], det2['bbox'])
                feat2 = self.feature_extractor.extract_roi_feature(img2, det2['bbox'])
                feat_sim = self.feature_extractor.compute_similarity(feat1, feat2)
                
                # Combined score
                score = 0.4 * iou + 0.6 * feat_sim
                
                if score > best_score and score > self.config.feature_similarity_threshold:
                    best_score = score
                    best_match = det2
                    best_idx = idx2
            
            if best_match is None:
                removed_objs.append(det1['class_name'])
            else:
                matched_idx2.add(best_idx)
                
                # Check if position changed
                iou = self.compute_iou(det1['bbox'], best_match['bbox'])
                pos_shift = self.compute_position_shift(det1['bbox'], best_match['bbox'], img1.shape)
                
                if iou < self.config.iou_threshold or pos_shift > self.config.position_change_threshold:
                    changed_objs.append(det1['class_name'])
        
        # Unmatched objects in img2 are added
        added_objs = [dets2[i]['class_name'] for i in range(len(dets2)) if i not in matched_idx2]
        
        return {
            'added': added_objs,
            'removed': removed_objs,
            'changed': changed_objs
        }

# ============================================================================
# MAIN PIPELINE
# ============================================================================

class SpotTheDifferenceV3:
    """Complete Solution V3 Pipeline"""
    
    def __init__(self, config: Config):
        self.config = config
        self.aligner = ImageAligner(config)
        self.detector = ObjectDetector(config)
        self.change_engine = ChangeDetectionEngine(config)
    
    def load_image_pair(self, img_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load image pair from data directory"""
        img1_path = os.path.join(self.config.data_dir, f"{img_id}_1{self.config.img_extension}")
        img2_path = os.path.join(self.config.data_dir, f"{img_id}_2{self.config.img_extension}")
        
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            raise FileNotFoundError(f"Could not load images for {img_id}")
        
        return img1, img2
    
    def format_output(self, obj_list: List[str]) -> str:
        """Format object list for output (use 'none' if empty)"""
        if not obj_list:
            return 'none'
        # Remove duplicates while preserving order
        seen = set()
        unique_objs = []
        for obj in obj_list:
            if obj not in seen:
                seen.add(obj)
                unique_objs.append(obj)
        return ' '.join(unique_objs)
    
    def process_image_pair(self, img_id: str) -> Dict[str, str]:
        """Process a single image pair"""
        try:
            # Load images
            img1, img2 = self.load_image_pair(img_id)
            
            # Preprocess and align
            img1_proc, img2_proc = self.aligner.preprocess(img1, img2)
            
            # Detect objects
            dets1 = self.detector.detect(img1_proc)
            dets2 = self.detector.detect(img2_proc)
            
            # Compare and classify changes
            changes = self.change_engine.match_objects(img1_proc, img2_proc, dets1, dets2)
            
            # Format output
            result = {
                'img_id': img_id,
                'added_objs': self.format_output(changes['added']),
                'removed_objs': self.format_output(changes['removed']),
                'changed_objs': self.format_output(changes['changed'])
            }
            
            return result
        
        except Exception as e:
            print(f"Error processing {img_id}: {e}")
            return {
                'img_id': img_id,
                'added_objs': 'none',
                'removed_objs': 'none',
                'changed_objs': 'none'
            }
    
    def process_test_dataset(self):
        """Process entire test dataset and create submission"""
        print("=" * 70)
        print("Solution V3 - Processing Test Dataset")
        print("=" * 70)
        print(f"Data directory: {self.config.data_dir}")
        print(f"Test CSV: {self.config.test_csv}")
        print(f"Output: {self.config.output_csv}")
        print(f"Device: {self.config.device}")
        print("=" * 70)
        
        # Load test CSV
        test_df = pd.read_csv(self.config.test_csv)
        print(f"\nProcessing {len(test_df)} test image pairs...")
        
        results = []
        
        # Process each image pair with progress bar
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Processing"):
            img_id = str(row['img_id'])
            result = self.process_image_pair(img_id)
            results.append(result)
        
        # Create submission DataFrame
        submission_df = pd.DataFrame(results)
        submission_df.to_csv(self.config.output_csv, index=False)
        
        print(f"\n{'=' * 70}")
        print(f"✓ Submission saved to: {self.config.output_csv}")
        print(f"✓ Total predictions: {len(submission_df)}")
        print("=" * 70)
        
        # Show sample predictions
        print("\nSample Predictions:")
        print(submission_df.head(10).to_string(index=False))

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Initialize configuration
    config = Config()
    
    # Verify paths exist
    if not os.path.exists(config.data_dir):
        print(f"ERROR: Data directory not found: {config.data_dir}")
        exit(1)
    
    if not os.path.exists(config.test_csv):
        print(f"ERROR: Test CSV not found: {config.test_csv}")
        exit(1)
    
    # Initialize pipeline
    pipeline = SpotTheDifferenceV3(config)
    
    # Process test dataset and create submission
    pipeline.process_test_dataset()
    
    print("\n✓ Solution V3 execution complete!")