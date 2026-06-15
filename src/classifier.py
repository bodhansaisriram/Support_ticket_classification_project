import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.svm import LinearSVC

from sklearn.naive_bayes import MultinomialNB

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from src.preprocess import preprocess_text


class TicketClassifier:

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )

        self.models = {
            "svm": LinearSVC(),
            "nb": MultinomialNB(),
            "lr": LogisticRegression(max_iter=1000)
        }

        self.best_model = None

    def train(self, df):

        df["clean_text"] = df["Document"].apply(
            preprocess_text
        )

        X = df["clean_text"]

        y = df["Topic_group"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_train_vec = self.vectorizer.fit_transform(
            X_train
        )

        X_test_vec = self.vectorizer.transform(
            X_test
        )

        best_accuracy = 0

        for name, model in self.models.items():

            model.fit(
                X_train_vec,
                y_train
            )

            predictions = model.predict(
                X_test_vec
            )

            acc = accuracy_score(
                y_test,
                predictions
            )

            print(f"{name}: {acc:.4f}")

            if acc > best_accuracy:

                best_accuracy = acc

                self.best_model = model

        print(
            f"Best Accuracy: {best_accuracy:.4f}"
        )

        final_predictions = self.best_model.predict(
            X_test_vec
        )

        print(
            classification_report(
                y_test,
                final_predictions
            )
        )

        return (
            self.best_model,
            self.vectorizer
        )

    def save_models(self):

        joblib.dump(
            self.best_model,
            "models/category_model.pkl"
        )

        joblib.dump(
            self.vectorizer,
            "models/tfidf_vectorizer.pkl"
        )

    def load_models(self):

        self.best_model = joblib.load(
            "models/category_model.pkl"
        )

        self.vectorizer = joblib.load(
            "models/tfidf_vectorizer.pkl"
        )

    def predict(self, text):

        cleaned = preprocess_text(text)

        vector = self.vectorizer.transform(
            [cleaned]
        )

        prediction = self.best_model.predict(
            vector
        )[0]

        return prediction