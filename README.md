# ML_coding
The Machine Learning / Computer Vision coding questions that an interviewer could derive from my resume projects, experience, and skills. I've grouped them by topic.

### Python & NumPy Coding

**Easy**

	1.	Implement IoU (Intersection over Union) between two bounding boxes.
	2.	Write Non-Maximum Suppression (NMS) from scratch.
	3.	Calculate Precision, Recall, and F1 Score.
	4.	Resize an image using OpenCV.
	5.	Convert a grayscale image to binary using thresholding.
	6.	Implement a sliding window over an image.
	7.	Find the centroid of a bounding box.
	8.	Write code to normalize image pixels.
**Medium**

	1.	Implement cosine similarity between two feature vectors.
	2.	Write a function to calculate Euclidean distance between embeddings.
	3.	Implement softmax from scratch.
	4.	Implement a confusion matrix without sklearn.
	5.	Write a data loader for images and labels.
	6.	Implement image tiling (640×640 patches with overlap).
	7.	Merge detections from overlapping tiles using NMS.
	8.	Implement a rolling average FPS calculator.
	9.	Track objects using IoU matching.
**Hard**

	1.	Implement ByteTrack-style association using IoU.
	2.	Implement Kalman Filter-based tracking.
	3.	Implement Hungarian Algorithm for object matching.
	4.	Write a multi-threaded image processing pipeline.
	5.	Design a video analytics pipeline that processes frames asynchronously.

### CNN & Deep Learning Coding

**Easy**

	1.	Implement a CNN in PyTorch.
	2.	Build a custom Dataset class.
	3.	Write a training loop in PyTorch.
	4.	Implement data augmentation.
	5.	Freeze backbone layers during training.
	6.	Save and load model checkpoints.

**Medium**

	1.	Implement Batch Normalization using PyTorch modules.
	2.	Implement Residual Blocks (ResNet).
	3.	Implement Depthwise Separable Convolution.
	4.	Build a U-Net architecture.
	5.	Implement Dice Loss.
	6.	Implement Focal Loss.
	7.	Implement Knowledge Distillation training.

**Hard**

	1.	Implement ArcFace loss.
	2.	Implement MagFace regularization.
	3.	Implement Sub-center ArcFace.
	4.	Write a custom mixed-precision training loop using AMP.
	5.	Implement gradient accumulation.
	6.	Write a distributed training script.

### Object Detection (YOLO)

**Easy**

	1.	Calculate IoU.
	2.	Implement NMS.
	3.	Parse YOLO annotation files.
	4.	Convert VOC annotations to YOLO format.
	5.	Draw bounding boxes on images.

**Medium**

	1.	Calculate mAP@0.5.
	2.	Calculate mAP@0.5:0.95.
	3.	Implement anchor box matching.
	4.	Write YOLO inference code using ONNX Runtime.
	5.	Build an evaluation pipeline for object detection.
	6.	Create a custom YOLO dataset loader.

**Hard**

	1.	Design a small-object detection pipeline for UAV imagery.
	2.	Implement tiled inference with overlap.
	3.	Merge tile predictions correctly.
	4.	Optimize detector inference for CPU deployment.
	5.	Write post-processing for batched detections.

### Face Recognition Coding

**Easy**

	1.	Compute cosine similarity between embeddings.
	2.	Implement nearest-neighbor face matching.
	3.	Normalize feature embeddings.

**Medium**

	1.	Build a face verification pipeline.
	2.	Calculate FNMR and FMR.
	3.	Implement threshold-based verification.
	4.	Generate face embeddings using a backbone network.
    
**Hard**

	1.	Implement ArcFace loss mathematically.
	2.	Implement MagFace adaptive margins.
	3.	Build template aggregation from multiple face images.
	4.	Implement Sub-center ArcFace with K centers.
	5.	Compute ROC, EER, FNMR@FMR.

### Semantic Segmentation Coding

**Easy**

	1.	Convert mask images to class labels.
	2.	Calculate pixel accuracy.
	3.	Visualize segmentation masks.

**Medium**

	1.	Compute IoU.
	2.	Compute Dice Score.
	3.	Implement Dice Loss.
	4.	Build a segmentation training loop.
	5.	Create custom segmentation datasets.

**Hard**

	1.	Implement BiSeNet architecture.
	2.	Implement multi-class Dice Loss.
	3.	Build a real-time segmentation inference pipeline.


### Quantization & Deployment Coding

**Easy**

	1.	Convert a PyTorch model to ONNX.
	2.	Load an ONNX model using ONNX Runtime.
	3.	Benchmark inference latency.

**Medium**

	1.	Implement model benchmarking script.
	2.	Compare FP32 vs INT8 memory usage.
	3.	Quantize a model using TFLite.
	4.	Export PyTorch → ONNX → TFLite.

**Hard**

	1.	Implement calibration dataset generation.
	2.	Perform post-training quantization.
	3.	Implement quantization-aware training.
	4.	Analyze layer-wise quantization error.
	5.	Optimize inference for NPU deployment.

### Tracking Coding

**Easy**

	1.	Compute centroid distance.
	2.	Match detections frame-to-frame.

**Medium**

	1.	Implement IoU-based tracking.
	2.	Implement velocity-based association.
	3.	Track IDs across frames.
	4.	Handle missed detections.

**Hard**

	1.	Implement ByteTrack.
	2.	Implement DeepSORT.
	3.	Design occlusion recovery logic.
	4.	Build a tracker without Re-ID.

### ML Theory + Coding Combined

	1.	Implement Logistic Regression from scratch.
	2.	Implement KNN from scratch.
	3.	Implement K-Means from scratch.
	4.	Implement PCA using NumPy.
	5.	Implement Gradient Descent.
	6.	Implement Linear Regression.
	7.	Implement Decision Tree splitting.
	8.	Implement Cross Entropy Loss.
	9.	Implement Adam Optimizer.
	10.	Implement Batch Normalization forward pass.
	11.	Implement Multi-Head Attention.
	12.	Implement Self-Attention.
	13.	Build a simple Vision Transformer block.

### these 15:
	1.	IoU implementation
	2.	NMS implementation
	3.	mAP@0.5 calculation
	4.	Custom PyTorch Dataset
	5.	Training loop in PyTorch
	6.	Mixed Precision (AMP) training code
	7.	YOLO inference using ONNX Runtime
	8.	Image tiling with overlap
	9.	Detection merging after tiling
	10.	Cosine similarity for face recognition
	11.	ArcFace loss implementation
	12.	Dice Loss implementation
	13.	IoU-based object tracking
	14.	Quantization (FP32 → INT8) workflow
	15.	ONNX export and deployment pipeline

