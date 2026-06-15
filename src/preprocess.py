import re
import nltk
import spacy

from nltk.corpus import stopwords

# Download once
try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

# Load spaCy model
nlp = spacy.load("en_core_web_sm")


def clean_text(text):

    text = str(text)

    # lowercase
    text = text.lower()

    # remove urls
    text = re.sub(r"http\\S+", "", text)

    # remove emails
    text = re.sub(r"\\S+@\\S+", "", text)

    # remove punctuation/numbers
    text = re.sub(r"[^a-zA-Z ]", " ", text)

    # remove extra spaces
    text = re.sub(r"\\s+", " ", text)

    return text.strip()


def preprocess_text(text):

    text = clean_text(text)

    doc = nlp(text)

    tokens = []

    for token in doc:

        if token.text in stop_words:
            continue

        if len(token.text) < 2:
            continue

        tokens.append(token.lemma_)

    return " ".join(tokens)