import pandas as pd

from src.classifier import TicketClassifier


def main():

    print(
        "Loading dataset..."
    )

    df = pd.read_csv(
        "data/tickets.csv"
    )

    print(
        f"Dataset Shape: {df.shape}"
    )

    classifier = TicketClassifier()

    classifier.train(df)

    classifier.save_models()

    print(
        "Training Complete!"
    )

    print(
        "Models Saved Successfully."
    )


if __name__ == "__main__":
    main()