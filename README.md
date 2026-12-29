## 🌿 Potato Plant Disease Detection System using Deep Learning

An AI-powered web application that detects diseases in potato plants (leaf and tuber) in real time using Convolutional Neural Networks (CNNs), transfer learning, and computer vision.

🔗 **Live Interactive Demo:** [Launch Potato Plant Disease Detection App](https://potatoplantdiseasedetection-bcj4h7ksybpcdalm76jaa3.streamlit.app/)

📌 Overview

Potato crops are highly susceptible to diseases such as Early Blight, Late Blight, and tuber infections that can severely reduce agricultural yield. Traditional manual inspection is slow, subjective, and prone to human error.
This project provides an automated, fast, and accurate diagnostic platform using deep learning to classify plant diseases from uploaded or captured images, complete with confidence scores, treatment recommendations, prediction history, and an integrated assistant.

🚀 Key Features

• Dual-Target Disease Detection: Classifies diseases across both potato leaves and potato tubers.
• Flexible Image Input: Supports direct image upload and real-time camera capture.
• Confidence Scoring & Diagnostics: Outputs predicted disease classes alongside model confidence probabilities.
• Actionable Treatment Recommendations: Provides targeted remedies and preventive measures for detected diseases.
• User Authentication & Prediction History: Tracks user sessions and stores past diagnostic records in SQLite (potato_app.db).
• Interactive AI Assistant (chatbot.py): Built-in helper to answer plant care and disease queries.

🧠 Methodology & Model Architecture

The system leverages transfer learning and data augmentation across multiple CNN architectures:
• InceptionV3 (potato_leaf_model.h5) → Leaf disease classification
• EfficientNet-B3 (final_model_B3.keras) → Tuber disease classification

Inference Workflow

1. Input Acquisition: Upload a leaf/tuber image or capture one via camera.
2. Preprocessing: Resize, color-space conversion, and pixel normalization via OpenCV & NumPy.
3. Model Routing: Select detection mode (Leaf vs. Tuber) to load the corresponding fine-tuned CNN weights.
4. Classification: Compute softmax class probabilities and confidence score.
5. Post-Processing: Display treatment guidance and log the result to SQLite.

📊 Model Performance

Model Architecture Classification Task Validation Accuracy
InceptionV3
Potato Leaf Disease Detection 94.58%
EfficientNet-B3
Potato Tuber Disease Detection 98.76%

🛠️ Tech Stack

• Language: Python
• Deep Learning: TensorFlow, Keras
• Computer Vision & Data: OpenCV (opencv-python-headless), NumPy, Pillow, scikit-learn, Pandas
• Web Application & UI: Streamlit, streamlit-option-menu
• Database: SQLite (potato_app.db)

## 📁 Project Structure

```text
Potato_plant_disease_detection/
├── sample_images/              # Sample leaf & tuber images for live testing
├── app1.py                     # Main Streamlit application & inference pipeline
├── about.py                    # Project overview & model documentation page
├── chatbot.py                  # Interactive plant care assistant module
├── potato_leaf_model.h5        # Trained InceptionV3 weights (Leaf classification)
├── final_model_B3.keras        # Trained EfficientNet-B3 weights (Tuber classification)
├── potato_app.db               # SQLite database for user accounts & history
├── packages.txt                # Linux system dependencies for OpenCV
├── requirements.txt            # Python package dependencies
└── README.md
```

## ⚙️ Local Installation & Setup

1. Clone the repository:bash
   git clone https://github.com/Yashas-021/Potato_plant_disease_detection.git
   cd Potato_plant_disease_detection
   Use code with caution.

2. Create and activate a virtual environment:bash
   python -m venv venv

   Windows:

   .\venv\Scripts\activate

   macOS/Linux:

   source venv/bin/activate
   Use code with caution.

3. Install dependencies:bash
   pip install -r requirements.txt
   Use code with caution.

4. Run the Streamlit app:bash
   python -m streamlit run app1.py
   Use code with caution.

## 🧪 Quick Testing

1. Open the live demo (or run locally).
2. Register/Log in via the sidebar menu.
3. Download any test image from the sample_images/ folder in this repository.
4. Upload the image, select Leaf or Tuber detection, and view the predicted disease, confidence score, and treatment recommendations.
