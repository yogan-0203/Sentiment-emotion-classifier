import json
import os

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score

from processing_layer import process_text
from baseline import analyze_baseline
from local_classifier import classify_text


def main() -> None:
    base_dir = os.path.dirname(__file__)
    dataset_path = os.path.join(base_dir, "evaluation_dataset.csv")
    results_path = os.path.join(base_dir, "evaluation_results.json")

    df = pd.read_csv(dataset_path)

    true_sentiment_model = []
    pred_sentiment_model = []

    true_emotion_model = []
    pred_emotion_model = []

    true_sentiment_vader = []
    pred_sentiment_vader = []

    for idx, row in df.iterrows():
        text = row["text"]
        true_sentiment = row["sentiment"]
        true_emotion = row["emotion"]

        processing_result = process_text(
            text if isinstance(text, str) else ""
        )

        if not processing_result.is_valid:
            print(
                f"Row {idx} skipped (invalid input): "
                f"{processing_result.error_message}"
            )
            continue

        processed_text = processing_result.processed_text

        vader_result = analyze_baseline(processed_text)

        true_sentiment_vader.append(true_sentiment)
        pred_sentiment_vader.append(vader_result.vader_sentiment)

        try:
            prediction = classify_text(processing_result.normalized_text)
        except Exception as error:
            print(f"Row {idx} skipped (local model failed): {error}")
            continue

        true_sentiment_model.append(true_sentiment)
        pred_sentiment_model.append(prediction.sentiment)
        true_emotion_model.append(true_emotion)
        pred_emotion_model.append(prediction.emotion)

    if true_sentiment_model:
        model_sentiment_accuracy = accuracy_score(
            true_sentiment_model,
            pred_sentiment_model
        )

        model_sentiment_macro_precision = precision_score(
            true_sentiment_model,
            pred_sentiment_model,
            average="macro",
            zero_division=0
        )
    else:
        model_sentiment_accuracy = 0.0
        model_sentiment_macro_precision = 0.0

    if true_sentiment_vader:
        vader_sentiment_accuracy = accuracy_score(
            true_sentiment_vader,
            pred_sentiment_vader
        )

        vader_sentiment_macro_precision = precision_score(
            true_sentiment_vader,
            pred_sentiment_vader,
            average="macro",
            zero_division=0
        )
    else:
        vader_sentiment_accuracy = 0.0
        vader_sentiment_macro_precision = 0.0

    if true_emotion_model:
        model_emotion_accuracy = accuracy_score(
            true_emotion_model,
            pred_emotion_model
        )

        model_emotion_macro_precision = precision_score(
            true_emotion_model,
            pred_emotion_model,
            average="macro",
            zero_division=0
        )
    else:
        model_emotion_accuracy = 0.0
        model_emotion_macro_precision = 0.0

    results = {
        "model_sentiment_accuracy": float(model_sentiment_accuracy),
        "model_sentiment_macro_precision": float(
            model_sentiment_macro_precision
        ),
        "vader_sentiment_accuracy": float(vader_sentiment_accuracy),
        "vader_sentiment_macro_precision": float(
            vader_sentiment_macro_precision
        ),
        "model_emotion_accuracy": float(model_emotion_accuracy),
        "model_emotion_macro_precision": float(
            model_emotion_macro_precision
        ),
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(
        f"Model sentiment accuracy: "
        f"{results['model_sentiment_accuracy']:.2%}"
    )

    print(
        f"Model sentiment macro precision: "
        f"{results['model_sentiment_macro_precision']:.2%}"
    )

    print(
        f"VADER sentiment accuracy: "
        f"{results['vader_sentiment_accuracy']:.2%}"
    )

    print(
        f"VADER sentiment macro precision: "
        f"{results['vader_sentiment_macro_precision']:.2%}"
    )

    print(
        f"Model emotion accuracy: "
        f"{results['model_emotion_accuracy']:.2%}"
    )

    print(
        f"Model emotion macro precision: "
        f"{results['model_emotion_macro_precision']:.2%}"
    )


if __name__ == "__main__":
    main()