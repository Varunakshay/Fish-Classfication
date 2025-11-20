Fish Image Classification Project

This project builds a deep learning model to classify different fish species using Convolutional Neural Networks (CNN) and Transfer Learning (MobileNetV2). A Streamlit web application is included to upload fish images and get predictions instantly.

Project Features

Multiclass image classification

CNN model trained from scratch

Transfer Learning using MobileNetV2

Best model auto-saving

Confusion matrix, accuracy, precision, recall, F1-score

Streamlit web app for deployment

Clean and beginner-friendly project structure

Project Folder Structure

Fish Classification/
│
├── data/
│ └── train/
│ ├── class1/
│ ├── class2/
│ ├── class3/
│ └── ...
│
├── venv/
├── data_prep.py
├── train_simple_cnn.py
├── train_transfer.py
├── evaluate_and_plot.py
├── app.py
├── class_indices.json
├── requirements.txt
└── README.md

Installation Instructions

STEP 1: Create and activate virtual environment (Windows):
python -m venv venv
.\venv\Scripts\Activate.ps1

STEP 2: Install dependencies:
pip install -r requirements.txt

Important: TensorFlow supports Python 3.10 or 3.11. It does NOT support Python 3.12+.
Preparing the Dataset
Place your dataset inside:
data/train/<class_name>/

Example:
data/train/salmon/
data/train/tuna/
data/train/trout/
Each folder must contain images belonging to that fish class.
Data Preprocessing

Run:
python data_prep.py

This script:
✔ loads images
✔ applies augmentation
✔ creates train/validation splits
✔ generates class_indices.json

Training Models

Option A: CNN from scratch
Run:
python train_simple_cnn.py
Output: best_simple_cnn.h5

Option B: Transfer Learning (Recommended)
Run:
python train_transfer.py

Outputs:

best_mobilenet.h5
best_mobilenet_finetuned.h5
class_indices.json

Running the Streamlit Web App

To launch the app:

-> streamlit run app.py

Steps:

-> Browser opens automatically
-> Upload a fish image
-> Model predicts the species and confidence score

Technologies Used:

-> Python
-> TensorFlow / Keras
-> MobileNetV2
-> Scikit-Learn
-> Matplotlib
-> Seaborn
-> Streamlit

Conclusion:

This project demonstrates training a multiclass image classifier using CNN and Transfer Learning, evaluating the model, and deploying it in an interactive web application using Streamlit.

Dataset Link -> https://drive.google.com/drive/folders/18zfLU7YOJLQAjL_G-2AiEOzdejuf1Apb?usp=sharing