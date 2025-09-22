from flask import Flask, request, jsonify
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import joblib
import os

# -----------------------------
# 1️⃣ Initialize Flask
# -----------------------------
app = Flask(__name__)

# -----------------------------
# 2️⃣ Define paths & device
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "distilbert_model.pt")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
TOKENIZER_NAME = "distilbert-base-uncased"

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# -----------------------------
# 3️⃣ Load model, tokenizer & label encoder
# -----------------------------
# Load DistilBERT model
model = DistilBertForSequenceClassification.from_pretrained(
    TOKENIZER_NAME,
    num_labels=3
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained(TOKENIZER_NAME)

# Load label encoder
le = joblib.load(LABEL_ENCODER_PATH)

# -----------------------------
# 4️⃣ Define /predict endpoint
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Tokenize input
        encoding = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        # Model prediction
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)
            label = le.inverse_transform(pred_idx.cpu().numpy())[0]

        return jsonify({"label": label, "confidence": float(conf.cpu().numpy())})

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

# -----------------------------
# 5️⃣ Run Flask app
# -----------------------------
if __name__ == "__main__":
    # host="0.0.0.0" makes it accessible from your LAN, port=5000
    app.run(host="0.0.0.0", port=5000, debug=True)
