# **Deep Learning with PyTorch – Session 15**
### **Two-Stage Vision Pipelines: Detection → Classification**
---
## **Session Objective**
By the end of this session, the student will:
* **Understand** how to connect two vision models in sequence
* **Implement** object detection followed by classification
* **Handle** coordinate transformations and data passing between stages
* **Compare** pipeline performance vs individual model performance
---
## **Session Timeline (1 Hour)**
| Time      | Activity                                                    |
| --------- | ----------------------------------------------------------- |
| 0:00-0:05 | 1. Check-in + Two-Stage Pipeline Overview                 |
| 0:05-0:30 | 2. Guided Example: Detection→Classification Pipeline       |
| 0:30-0:55 | 3. Solo Exercise: Build Your Own Two-Stage Pipeline       |
| 0:55-1:00 | 4. Results Discussion & Pipeline Design Principles        |
---I've created a focused two-stage pipeline session that simplifies the concept to **Detection → Classification** only. Here's what's different:

## **Key Simplifications:**
- **Removed segmentation** to focus on core pipeline concepts
- **Clearer data flow**: Image → Detector → Crop → Classifier → Results
- **More manageable scope** for a first session on multi-stage systems

## **Part 1: Guided Example (25 minutes)**
- Complete working pipeline that demonstrates every step
- Clear stage separation with detailed logging
- Focus on **coordinate transformations** (normalized → pixels)
- Shows **error propagation** concepts simply

## **Part 2: Solo Exercise (25 minutes)**
- **20 focused TODOs** building from basic to advanced
- **Multi-object detection** to add complexity without overwhelming
- Progressive difficulty: model setup → processing → visualization → evaluation

## **Core Learning Objectives:**
1. **Pipeline Architecture**: How to connect two models sequentially
2. **Data Transformations**: Converting detector outputs to classifier inputs  
3. **Coordinate Systems**: Normalized vs pixel coordinates
4. **Performance Considerations**: Pipeline accuracy vs individual model accuracy

The exercise builds practical skills while keeping the conceptual load manageable for an introductory session. The student will understand the fundamental principles before moving to more complex three-stage systems in future sessions.