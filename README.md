# Face Mask Detection System

This project implements a real-time face mask detection system using TensorFlow, Keras, and OpenCV. It can detect whether a person is wearing a face mask or not using a webcam feed.

## Project Structure
```
face-mask-detection/
├── dataset/
│   ├── with_mask/
│   └── without_mask/
├── models/
│   ├── deploy.prototxt
│   ├── res10_300x300_ssd_iter_140000.caffemodel
│   └── mask_detector.model
├── train_mask_detector.py
├── detect_mask_video.py
└── requirements.txt
```

## Prerequisites
- Python 3.8+
- Webcam

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd face-mask-detection
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the required model files:
```bash
# Create models directory if it doesn't exist
mkdir -p models

# Download pre-trained face detector model
wget -O models/deploy.prototxt https://github.com/chuanqi305/MobileNet-SSD/raw/master/deploy.prototxt
wget -O models/res10_300x300_ssd_iter_140000.caffemodel https://github.com/chuanqi305/MobileNet-SSD/raw/9d9130e4f702618a084f5a03f8a566114fb09e6b/mobilenet_iter_73000.caffemodel
```

## Dataset Preparation
1. Create the following directory structure:
```
dataset/
├── with_mask/
└── without_mask/
```

2. Add your training images:
   - Place images of people wearing masks in `dataset/with_mask/`
   - Place images of people without masks in `dataset/without_mask/`

## Training the Model
Run the training script:
```bash
python train_mask_detector.py
```

This will:
1. Load and preprocess the dataset
2. Train the model
3. Save the trained model as `models/mask_detector.model`

## Running the Detection
To run the real-time face mask detection:
```bash
python detect_mask_video.py
```

## How to Use
1. Make sure your webcam is connected
2. Run the detection script
3. The system will detect faces and classify them as "Mask" or "No Mask"
4. Press 'q' to quit the application

## Output
- Green rectangle and "Mask" label: Person is wearing a mask
- Red rectangle and "No Mask" label: Person is not wearing a mask

## Notes
- For best results, ensure good lighting conditions
- The model works best with frontal face images
- Performance may vary based on hardware specifications
