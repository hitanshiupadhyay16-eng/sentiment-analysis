import os
import joblib
from flask import Flask, render_template, request, jsonify
import pandas as pd
from utils.preprocessing import clean_text, extract_features

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = os.path.join(app.root_path, 'model', 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join(app.root_path, 'model', 'vectorizer.pkl')

model = None
vectorizer = None

def load_model():
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Model files not found. Using TextBlob fallback for sentiment analysis.")

# Fallback method if Scikit-learn model fails to load or build
def analyze_fallback(text):
    from textblob import TextBlob
    blob = TextBlob(text)
    score = blob.sentiment.polarity
    if score > 0.1:
        sentiment = "Positive"
        confidence = min(0.5 + score / 2, 0.99)
    elif score < -0.1:
        sentiment = "Negative"
        confidence = min(0.5 + abs(score) / 2, 0.99)
    else:
        sentiment = "Neutral"
        confidence = 0.8
    return sentiment, confidence

load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_text():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
        
    text = data['text']
    
    # Process text
    cleaned_text = clean_text(text)
    features = extract_features(text)
    
    sentiment = "Neutral"
    confidence = 0.8
    
    if model and vectorizer:
        try:
            vec_text = vectorizer.transform([cleaned_text])
            prediction = model.predict(vec_text)[0]
            
            # Simple probability mock since MultinomialNB predict_proba might be uncalibrated
            proba = model.predict_proba(vec_text)[0]
            confidence = max(proba)
            sentiment = prediction
        except Exception as e:
            print(f"Prediction error: {e}")
            sentiment, confidence = analyze_fallback(text)
    else:
        sentiment, confidence = analyze_fallback(text)
        
    response = {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 1),
        "emotion": features["emotion"],
        "keywords": features["keywords"],
        "subjectivity": round(features["subjectivity"], 2)
    }
    
    return jsonify(response)

@app.route('/api/upload', methods=['POST'])
def analyze_upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file and file.filename.endswith('.csv'):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            df = pd.read_csv(filepath)
            
            # Find the best column for text
            text_col = None
            for col in ['review', 'comment', 'tweet', 'feedback', 'text']:
                if col in df.columns:
                    text_col = col
                    break
            
            if not text_col:
                text_col = df.columns[0] # Fallback to first column
                
            results = {"Positive": 0, "Negative": 0, "Neutral": 0}
            
            def get_sentiment(text):
                if model and vectorizer:
                    cleaned = clean_text(str(text))
                    vec_text = vectorizer.transform([cleaned])
                    return model.predict(vec_text)[0]
                else:
                    return analyze_fallback(str(text))[0]
            
            # Process up to 500 rows for performance
            sample_df = df.head(500).copy()
            sample_df['Sentiment'] = sample_df[text_col].apply(get_sentiment)
            
            counts = sample_df['Sentiment'].value_counts().to_dict()
            for k in results.keys():
                if k in counts:
                    results[k] = int(counts[k])
                    
            return jsonify({
                "total": int(len(sample_df)),
                "positive": results["Positive"],
                "negative": results["Negative"],
                "neutral": results["Neutral"],
                "distribution": results
            })
            
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    return jsonify({"error": "Invalid file format, please upload a CSV"}), 400

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5001)
