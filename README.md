# Smart Crop Recommendation System

A beginner-friendly Python machine-learning project that predicts a crop label from soil nutrients (N, P, K), temperature, humidity, soil pH and rainfall.

## Features
- Train a Random Forest classification model.
- Display model test accuracy.
- Enter soil and weather values in a Streamlit web app.
- Get a predicted crop and model confidence.

## Requirements
Python 3.9 or newer.

## Run locally
1. Open a terminal in this project folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train and save the model:
   ```bash
   python train_model.py
   ```
4. Start the web app:
   ```bash
   streamlit run app.py
   ```

## Dataset note
`Crop_recommendation.csv` in this starter project is a **synthetic demonstration dataset** generated for testing the complete workflow. It is not measured farm data and its accuracy/confidence must not be treated as real-world agricultural guidance. For a serious evaluation or deployment, replace it with a verified crop recommendation dataset and validate predictions with local agricultural experts.

## Inputs
N, P, K, temperature (°C), humidity (%), pH and rainfall (mm).

## Model
RandomForestClassifier from scikit-learn.
