import joblib
import pandas as pd
import os
from src.preprocessing import preprocess_text

def load_model():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

def predict_sentiment(text):
    model, vectorizer = load_model()

    cleaned_text = preprocess_text(text)
    text_vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(text_vector)[0]

    return prediction

def predict_csv(input_path, output_path="outputs/predictions/predictions.csv"):
    os.makedirs("outputs/predictions", exist_ok=True)

    model, vectorizer = load_model()

    df = pd.read_csv(input_path)

    if "comment" not in df.columns:
        raise ValueError("CSV must contain a 'comment' column.")

    df["cleaned_comment"] = df["comment"].apply(preprocess_text)
    df["predicted_sentiment"] = model.predict(vectorizer.transform(df["cleaned_comment"]))

    df.to_csv(output_path, index=False)

    print("Predictions saved successfully!")
    print("File saved at:", output_path)

    return df

if __name__ == "__main__":
    sample_text = "The app is very slow and disappointing"
    result = predict_sentiment(sample_text)

    print("Sample Text:", sample_text)
    print("Predicted Sentiment:", result)