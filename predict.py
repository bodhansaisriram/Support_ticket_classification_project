from src.classifier import TicketClassifier

from src.priority import (
    assign_priority
)


def main():

    classifier = TicketClassifier()

    classifier.load_models()

    while True:

        print("\n")

        ticket = input(
            "Enter Ticket Text: "
        )

        if ticket.lower() == "exit":
            break

        category = classifier.predict(
            ticket
        )

        priority = assign_priority(
            ticket
        )

        print(
            f"\nCategory : {category}"
        )

        print(
            f"Priority : {priority}"
        )


if __name__ == "__main__":
    main()