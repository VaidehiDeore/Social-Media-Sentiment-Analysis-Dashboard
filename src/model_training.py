import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.preprocessing import preprocess_text


def train_model():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs("outputs/visuals", exist_ok=True)

    df = pd.read_csv("data/raw/social_media_comments.csv")

    print("Original dataset shape:", df.shape)

    df["cleaned_comment"] = df["comment"].apply(preprocess_text)

    df.to_csv("data/processed/cleaned_social_media_comments.csv", index=False)

    X = df["cleaned_comment"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    best_model = None
    best_accuracy = 0
    best_model_name = ""

    report_lines = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        accuracy = accuracy_score(y_test, y_pred)

        print(f"{name} Accuracy: {accuracy:.4f}")

        report_lines.append(f"\n{name}")
        report_lines.append("=" * 50)
        report_lines.append(f"Accuracy: {accuracy:.4f}")
        report_lines.append(classification_report(y_test, y_pred))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name
            best_y_pred = y_pred

    joblib.dump(best_model, "models/sentiment_model.pkl")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

    with open("outputs/reports/classification_report.txt", "w") as f:
        f.write("\n".join(report_lines))
        f.write(f"\n\nBest Model: {best_model_name}")
        f.write(f"\nBest Accuracy: {best_accuracy:.4f}")

    cm = confusion_matrix(y_test, best_y_pred, labels=["Positive", "Negative", "Neutral"])

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Positive", "Negative", "Neutral"],
        yticklabels=["Positive", "Negative", "Neutral"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.savefig("outputs/visuals/confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    print("\nModel training completed successfully!")
    print("Best Model:", best_model_name)
    print("Best Accuracy:", round(best_accuracy, 4))
    print("Model saved at: models/sentiment_model.pkl")
    print("Vectorizer saved at: models/tfidf_vectorizer.pkl")
    print("Report saved at: outputs/reports/classification_report.txt")


if __name__ == "__main__":
    train_model()