import re

def clean_text(text):
    """
    Cleans raw social media text.
    Removes URLs, mentions, hashtags, numbers, punctuation, and extra spaces.
    """

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text