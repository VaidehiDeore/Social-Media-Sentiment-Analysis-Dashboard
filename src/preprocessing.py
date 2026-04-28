import nltk
from nltk.corpus import stopwords
from src.text_cleaning import clean_text

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    """
    Cleans text and removes stopwords.
    """

    cleaned = clean_text(text)
    words = cleaned.split()

    filtered_words = [word for word in words if word not in stop_words]

    return " ".join(filtered_words)