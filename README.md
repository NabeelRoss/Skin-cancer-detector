# 🔬 AI-Powered Skin Cancer Detector

A comprehensive deep learning application for the early detection and classification of skin lesions. This project utilizes **TensorFlow** for model training and **Streamlit** for an interactive web interface, offering both binary (Benign/Malignant) and multi-class (7 specific conditions) diagnoses.

## 🌟 Features

* **Dual-Model Architecture**:
    * **Binary Classifier**: Quickly identifies if a lesion is potentially *Benign* or *Malignant* using a custom CNN.
    * **Advanced Classifier**: Classifies lesions into 7 specific categories (e.g., Melanoma, Basal Cell Carcinoma) using **EfficientNetB0** trained on the HAM10000 dataset.
* **Explainable AI (XAI)**: Integrated **Grad-CAM** visualization to generate heatmaps, highlighting the specific regions of the image influencing the AI's prediction.
* **Analytics Dashboard**: Visualizes model performance, training accuracy/loss curves, and dataset class distributions.
* **User-Friendly Interface**: easy-to-use image uploader with immediate visual feedback and confidence scores.

## 📂 Project Structure

```text
skin-cancer-detector/
├── data/                  # Dataset storage (created dynamically)
├── model/                 # Saved models and training history
├── app.py                 # Main Streamlit application
├── preprocess.py          # Data preparation script for HAM10000
├── requirements.txt       # Python dependencies
└── train.py               # Training script for both models
