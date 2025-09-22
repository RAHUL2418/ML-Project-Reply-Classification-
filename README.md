SvaraAI Reply Classification Assignment
Overview

This project implements a reply classification pipeline to categorize email replies into three classes: positive, negative, and neutral.

It includes:

Part A – ML/NLP Pipeline: Data preprocessing, baseline model (Logistic Regression), and fine-tuned DistilBERT.

Part B – Deployment: Flask API with a /predict endpoint for real-time predictions.

Part C – Short Answer: Reasoning about dataset limitations, bias mitigation, and prompt strategies.

Folder structure :
svarai-assignment/
│── data/
│   └── replies.csv              # Provided dataset
│
│── notebooks/
│   └── notebook.ipynb           # ML/NLP pipeline (Part A)
│   └── distilbert_model.pt      # Trained DistilBERT model
│   └── label_encoder.pkl        # Saved label encoder
│
│── app/
│   ├── app.py                   # Flask API (Part B)
│   ├── test_api.py              # Script to test API
│   └── requirements.txt         # Project dependencies
│
│── answers.md                   # Part C – Short answers
│── README.md                    # This file
│── Dockerfile                   # Optional bonus


Test API

Use the test_api.py script to make a POST request:

python test_api.py


Example Output:

{
  "label": "positive",
  "confidence": 0.9995
}


Note: The /predict endpoint only accepts POST requests. Accessing it via a browser (GET request) will return “Not Found”.

Usage Example (Python)
import requests

url = "http://127.0.0.1:5000/predict"
data = {"text": "Looking forward to the demo!"}
response = requests.post(url, json=data)
print(response.json())

Notes

The DistilBERT model is fine-tuned on 3-class labels (positive, negative, neutral).

The baseline Logistic Regression model is available in notebook.ipynb.

Ensure distilbert_model.pt and label_encoder.pkl remain in the same folder as app.py.

Optional: You can create a Dockerfile for containerized deployment.

Author

Rahul R P – MSc Data Science, Coimbatore Institute of Technology
