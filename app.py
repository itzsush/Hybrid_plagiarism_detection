from flask import Flask, request, render_template_string
import numpy as np
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
import os

app = Flask(__name__)

# Load models
print("Loading models...")
sbert_model = SentenceTransformer("./sbert_mpnet_finetuned")
catboost_model = CatBoostClassifier()
catboost_model.load_model("checkpoints/model/catboost_model.cbm")
best_threshold = np.load("checkpoints/model/best_threshold.npy")
print(f"Models loaded! Best threshold: {best_threshold}")

def predict_plagiarism(text1, text2):
    # Compute embeddings
    emb1 = sbert_model.encode([text1], convert_to_numpy=True)
    emb2 = sbert_model.encode([text2], convert_to_numpy=True)

    # Compute features
    diff = np.abs(emb1 - emb2)
    prod = emb1 * emb2
    cos_sim = np.sum(emb1 * emb2, axis=1).reshape(-1, 1)

    features = np.hstack([diff, prod, cos_sim])

    # Predict
    prob = catboost_model.predict_proba(features)[0][1]
    prediction = "Plagiarized" if prob > best_threshold else "Not Plagiarized"

    return prediction, round(prob * 100, 2)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        text1 = request.form['text1']
        text2 = request.form['text2']
        if text1 and text2:
            prediction, confidence = predict_plagiarism(text1, text2)
            result = f"Prediction: {prediction} (Confidence: {confidence}%)"
        else:
            result = "Please enter both texts."

    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Plagiarism Detection</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .container {
                background-color: white;
                padding: 30px;
                border-radius: 8px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                color: #333;
                text-align: center;
                margin-bottom: 30px;
            }
            .form-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
                color: #555;
            }
            textarea {
                width: 100%;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 4px;
                font-family: Arial, sans-serif;
                font-size: 14px;
                resize: vertical;
            }
            button {
                background-color: #4CAF50;
                color: white;
                padding: 12px 24px;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                font-size: 16px;
                width: 100%;
            }
            button:hover {
                background-color: #45a049;
            }
            .result {
                margin-top: 20px;
                padding: 15px;
                border-radius: 4px;
                font-weight: bold;
                text-align: center;
            }
            .plagiarized {
                background-color: #ffebee;
                color: #c62828;
                border: 1px solid #ef5350;
            }
            .not-plagiarized {
                background-color: #e8f5e8;
                color: #2e7d32;
                border: 1px solid #4caf50;
            }
            .error {
                background-color: #fff3e0;
                color: #ef6c00;
                border: 1px solid #ff9800;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Plagiarism Detection Tool</h1>
            <form method="post">
                <div class="form-group">
                    <label for="text1">Original Text:</label>
                    <textarea id="text1" name="text1" rows="6" placeholder="Enter the original text here..."></textarea>
                </div>
                <div class="form-group">
                    <label for="text2">Suspected Text:</label>
                    <textarea id="text2" name="text2" rows="6" placeholder="Enter the text to check for plagiarism..."></textarea>
                </div>
                <button type="submit">Check for Plagiarism</button>
            </form>
            {% if result %}
            <div class="result {% if 'Plagiarized' in result %}plagiarized{% elif 'Not Plagiarized' in result %}not-plagiarized{% else %}error{% endif %}">
                {{ result }}
            </div>
            {% endif %}
        </div>
    </body>
    </html>
    """
    return render_template_string(html, result=result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)