

import argparse
import json

from .ticket_classifier import TicketClassifier


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--mode",

        choices=[
            "quality",
            "balanced",
            "fast"
        ],

        default="quality"

    )

    args = parser.parse_args()

    classifier = TicketClassifier(

        mode=args.mode,

        device="cpu"

    )

    records = [

        {
            "text": (
                "My phone keeps dropping calls."
            ),
            "context": []
        },

        {
            "text": (
                "I need to block my stolen SIM."
            ),
            "context": []
        }

    ]

    results = classifier.predict_batch(
        records,
        batch_size=1
    )

    assert len(results) == 2

    for result in results:

        assert result["intent"]
        assert result["sub_intent"]

        if args.mode != "fast":

            assert result["consistent"]

        if args.mode == "quality":

            assert 0 <= result["confidence"] <= 1

            assert result["calibrated"]

        else:

            assert result["confidence"] is None

            assert (

                result["routing_recommendation"]

                == "human_review"

            )

    print(

        json.dumps(

            results,

            indent=2,

            ensure_ascii=False

        )

    )

    print("Проверка работоспособности пройдена.")


if __name__ == "__main__":

    main()
