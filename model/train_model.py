import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import sys

# Ensure utils directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.preprocessing import clean_text

DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'reviews.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'vectorizer.pkl')

def generate_dummy_data():
    """Generates a dummy dataset if one doesn't exist."""
    print("Generating dummy dataset...")
    data = [
        {"review": "This product is amazing and works perfectly.", "sentiment": "Positive"},
        {"review": "I love this! Best purchase ever.", "sentiment": "Positive"},
        {"review": "Absolutely fantastic, highly recommended.", "sentiment": "Positive"},
        {"review": "Very good quality, I am happy with it.", "sentiment": "Positive"},
        {"review": "Great service and fast delivery.", "sentiment": "Positive"},
        
        {"review": "Terrible product, broke after one use.", "sentiment": "Negative"},
        {"review": "I hate this. Worst purchase ever.", "sentiment": "Negative"},
        {"review": "Do not buy this, it is a scam.", "sentiment": "Negative"},
        {"review": "Very poor quality, totally disappointed.", "sentiment": "Negative"},
        {"review": "Customer service was awful and unhelpful.", "sentiment": "Negative"},
        
        {"review": "It's okay, neither good nor bad.", "sentiment": "Neutral"},
        {"review": "Average product, does the job.", "sentiment": "Neutral"},
        {"review": "I don't have strong feelings about this.", "sentiment": "Neutral"},
        {"review": "It is what it is.", "sentiment": "Neutral"},
        {"review": "Fairly standard, nothing special.", "sentiment": "Neutral"},
    ] * 20  # Replicate to get 300 samples
    
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Dataset saved to {DATASET_PATH}")

def train_and_evaluate():
    if not os.path.exists(DATASET_PATH):
        generate_dummy_data()
        
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    
    print("Cleaning text...")
    df['cleaned_review'] = df['review'].apply(clean_text)
    
    # Check if we have valid strings after cleaning
    df = df[df['cleaned_review'].str.strip() != '']
    
    X = df['cleaned_review']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    print("Saving model...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_and_evaluate()
