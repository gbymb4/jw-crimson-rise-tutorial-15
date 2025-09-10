"""
End-to-End Pipeline Optimization - Solo Exercise

Build and optimize a Detection → Classification pipeline with:
- MobileNet backbones for speed
- Joint training strategies
- Performance optimization techniques
- 96x96 resolution for maximum speed

Complete the TODOs to create a fully optimized pipeline.

Run with: python solo_pipeline_exercise.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from PIL import Image, ImageDraw
import numpy as np
import random
import time

class OptimizedDetector(nn.Module):
    """Ultra-fast detector with MobileNet backbone"""
    def __init__(self):
        super().__init__()
        # TODO 1: Initialize MobileNetV2 backbone
        # Hint: Use weights='IMAGENET1K_V1' and replace classifier
        # Output should be 5 values: [x, y, w, h, objectness_score]
        pass
        
    def forward(self, x):
        # TODO 2: Implement forward pass with sigmoid activation
        # Hint: Apply sigmoid to ensure outputs are 0-1 range
        pass

class OptimizedClassifier(nn.Module):
    """Ultra-fast classifier with MobileNet backbone"""
    def __init__(self, num_classes=4):
        super().__init__()
        # TODO 3: Initialize MobileNetV2 classifier
        # Hint: Similar to detector but output num_classes
        pass
        
    def forward(self, x):
        # TODO 4: Implement forward pass
        # Hint: Just pass through backbone, no activation needed
        pass

class FastDataGenerator:
    """Optimized data generator for fast training"""
    
    def __init__(self, image_size=96):
        self.image_size = image_size
        self.colors = ['red', 'blue', 'green', 'yellow']
        
    def generate_batch_fast(self, batch_size):
        """Generate batch efficiently"""
        images, bboxes, classes = [], [], []
        
        for _ in range(batch_size):
            # TODO 5: Create white background image
            # Hint: Use Image.new() with RGB mode
            
            # TODO 6: Generate random shape parameters
            # Hint: Random color index, position, and size
            # Ensure shape fits within image bounds
            
            # TODO 7: Draw rectangle with random color
            # Hint: Use ImageDraw.rectangle()
            
            # TODO 8: Calculate normalized ground truth
            # Hint: Convert pixel coordinates to 0-1 range
            # Format: [center_x, center_y, width, height, objectness=1.0]
            
            pass
            
        return images, torch.stack(bboxes), torch.stack(classes)

class JointTrainer:
    """Handles joint training of both pipeline stages"""
    
    def __init__(self, detector, classifier, image_size=96):
        self.detector = detector
        self.classifier = classifier
        self.image_size = image_size
        
        # TODO 9: Setup optimizers for both models
        # Hint: Use Adam with different learning rates
        # Detector might need lower LR than classifier
        
        # TODO 10: Setup loss functions
        # Hint: MSE for bboxes, BCE for objectness, CrossEntropy for classes
        
        # Transform for ultra-fast training
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.data_gen = FastDataGenerator(image_size)
        
    def train_stage1_detector(self, epochs=3, batch_size=16):
        """Train detector with objectness scoring"""
        print(f"Training detector (Stage 1)...")
        
        self.detector.train()
        
        for epoch in range(epochs):
            epoch_bbox_loss = 0
            epoch_obj_loss = 0
            num_batches = 15  # Fast training
            
            for batch_idx in range(num_batches):
                # TODO 11: Generate training batch
                # Hint: Use data_gen.generate_batch_fast()
                
                # TODO 12: Convert images to tensor batch
                # Hint: Apply transform and stack into batch
                
                # TODO 13: Forward pass through detector
                # Hint: detector output is [x, y, w, h, objectness]
                
                # TODO 14: Compute detection losses
                # Hint: Split prediction into bbox and objectness parts
                # Use MSE for bbox, BCE for objectness
                
                # TODO 15: Backward pass and optimization
                # Hint: Zero gradients, backward, step
                
                pass
                
            avg_bbox = epoch_bbox_loss / num_batches
            avg_obj = epoch_obj_loss / num_batches
            print(f"Epoch {epoch+1}: BBox Loss={avg_bbox:.4f}, Obj Loss={avg_obj:.4f}")
            
    def train_stage2_classifier(self, epochs=3, batch_size=16):
        """Train classifier on detected regions"""
        print(f"Training classifier (Stage 2)...")
        
        self.detector.eval()  # Freeze detector
        self.classifier.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            epoch_acc = 0
            num_batches = 15
            
            for batch_idx in range(num_batches):
                # Generate batch
                images, bbox_gt, class_gt = self.data_gen.generate_batch_fast(batch_size)
                
                # TODO 16: Get detector predictions for cropping
                # Hint: Run images through detector to get predicted bboxes
                
                # TODO 17: Create crops using detected bboxes
                # Hint: Convert normalized coords to pixels, crop images
                
                # TODO 18: Forward pass through classifier
                # Hint: Process cropped regions through classifier
                
                # TODO 19: Compute classification loss and accuracy
                # Hint: CrossEntropy loss, accuracy from argmax
                
                # TODO 20: Update classifier only
                # Hint: Zero classifier optimizer, backward, step
                
                pass
                
            avg_loss = epoch_loss / num_batches
            avg_acc = epoch_acc / num_batches  
            print(f"Epoch {epoch+1}: Cls Loss={avg_loss:.4f}, Acc={avg_acc:.3f}")
            
    def joint_fine_tune(self, epochs=2, batch_size=8):
        """Fine-tune both models together end-to-end"""
        print(f"Joint fine-tuning both stages...")
        
        self.detector.train()
        self.classifier.train()
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 10
            
            for batch_idx in range(num_batches):
                # TODO 21: Generate batch and process through detector
                # Hint: Get detection predictions
                
                # TODO 22: Create differentiable crops
                # Hint: Use predicted bboxes to crop (carefully handle gradients)
                
                # TODO 23: Process crops through classifier
                # Hint: Forward through classifier
                
                # TODO 24: Compute combined loss
                # Hint: Weighted sum of detection + classification losses
                
                # TODO 25: Joint optimization step
                # Hint: Update both optimizers together
                
                pass
                
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1}: Joint Loss={avg_loss:.4f}")
            
    def optimize_pipeline(self):
        """Full pipeline optimization"""
        print("=== OPTIMIZING PIPELINE END-TO-END ===")
        print(f"Resolution: {self.image_size}x{self.image_size}")
        
        start_time = time.time()
        
        # Stage 1: Train detector
        self.train_stage1_detector()
        
        # Stage 2: Train classifier  
        self.train_stage2_classifier()
        
        # Stage 3: Joint fine-tuning
        self.joint_fine_tune()
        
        training_time = time.time() - start_time
        print(f"Total training time: {training_time:.1f}s")
        
        # Set to eval mode
        self.detector.eval()
        self.classifier.eval()

class OptimizedPipeline:
    """Fast inference pipeline"""
    
    def __init__(self, detector, classifier, transform):
        self.detector = detector
        self.classifier = classifier
        self.transform = transform
        
    def fast_inference(self, image_path, conf_threshold=0.5):
        """Ultra-fast pipeline inference"""
        start_time = time.time()
        
        # Load and preprocess
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)
        
        # TODO 26: Fast detection
        # Hint: Single forward pass, extract bbox and confidence
        
        # TODO 27: Check objectness threshold
        # Hint: Only proceed if objectness > conf_threshold
        
        # TODO 28: Fast crop and classify
        # Hint: Crop using detected bbox, single classification forward pass
        
        inference_time = time.time() - start_time
        
        # TODO 29: Return results with timing
        # Hint: Include predicted class, confidence, inference time
        
        pass
        
    def benchmark_speed(self, test_images):
        """Benchmark pipeline speed"""
        print(f"\n=== SPEED BENCHMARK ===")
        
        times = []
        successful = 0
        
        for img_path in test_images:
            # TODO 30: Time each inference
            # Hint: Measure time for fast_inference call
            
            pass
            
        if times:
            avg_time = np.mean(times)
            fps = 1.0 / avg_time if avg_time > 0 else 0
            print(f"Average inference time: {avg_time*1000:.1f}ms")
            print(f"Approximate FPS: {fps:.1f}")
            print(f"Success rate: {successful}/{len(test_images)}")

def create_diverse_test_set():
    """Create challenging test set"""
    test_paths = []
    
    # TODO 31: Create test images with various challenges
    # Hint: Different colors, sizes, positions
    # Include edge cases (small objects, corner positions)
    
    configs = [
        ('red', (10, 10, 40, 40)),      # Small object
        ('blue', (50, 20, 85, 55)),     # Medium object  
        ('green', (15, 60, 50, 90)),    # Different position
        ('yellow', (65, 65, 90, 90))    # Corner object
    ]
    
    for i, (color, (x1, y1, x2, y2)) in enumerate(configs):
        # TODO 32: Create test image
        # Hint: 96x96 white background, draw colored rectangle
        
        pass
        
    return test_paths

def main():
    """Build and optimize the complete pipeline"""
    print("END-TO-END PIPELINE OPTIMIZATION")
    print("=" * 40)
    
    # Initialize models
    detector = OptimizedDetector()
    classifier = OptimizedClassifier(num_classes=4)
    
    # TODO 33: Create trainer and optimize
    # Hint: Initialize JointTrainer and call optimize_pipeline()
    
    # Create fast transform
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # TODO 34: Create optimized pipeline for inference
    # Hint: Initialize OptimizedPipeline with trained models
    
    # TODO 35: Create test set and benchmark
    # Hint: Generate test images and run speed benchmark
    
    print(f"\n=== OPTIMIZATION SUMMARY ===")
    print("✓ MobileNetV2 backbone: Maximum speed")
    print("✓ 96x96 resolution: Ultra-fast inference") 
    print("✓ Joint training: Optimal end-to-end performance")
    print("✓ Objectness scoring: Better detection confidence")
    print("✓ Speed benchmarking: Performance measurement")

if __name__ == "__main__":
    main()

"""
TODO Summary (35 TODOs):

Model Architecture (1-4):
- Initialize MobileNet detector and classifier
- Implement forward passes

Data Generation (5-8):
- Fast synthetic data generation
- Efficient batch creation

Training Setup (9-10):  
- Optimizers and loss functions setup

Stage 1 Training (11-15):
- Detector training with objectness scoring

Stage 2 Training (16-20):
- Classifier training on detected regions  

Joint Training (21-25):
- End-to-end fine-tuning

Inference (26-29):
- Fast pipeline inference implementation

Benchmarking (30-32):
- Speed measurement and test set creation

Integration (33-35):
- Complete system assembly and evaluation

Key Learning Outcomes:
- Multi-stage training strategies
- Speed optimization techniques  
- End-to-end vs component-wise training
- Performance benchmarking methods
"""