from threading import Lock
from typing import Any

try:
    from response_schema import ClassificationResponse
except ImportError:  # pragma: no cover - fallback for package-style import
    from backend.response_schema import ClassificationResponse


SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

_model_lock = Lock()
_sentiment_pipeline = None
_emotion_pipeline = None

_EMOTION_LABELS = {
    "admiration": "admiration",
    "amusement": "amusement",
    "anger": "anger",
    "annoyance": "anger",
    "approval": "admiration",
    "caring": "love",
    "confusion": "confusion",
    "curiosity": "curiosity",
    "desire": "hope",
    "disappointment": "disappointment",
    "disapproval": "anger",
    "disgust": "disgust",
    "embarrassment": "embarrassment",
    "excitement": "excitement",
    "fear": "fear",
    "gratitude": "gratitude",
    "grief": "sadness",
    "joy": "joy",
    "love": "love",
    "nervousness": "anxiety",
    "optimism": "hope",
    "pride": "pride",
    "realization": "surprise",
    "relief": "relief",
    "remorse": "guilt",
    "sadness": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}


def _get_pipelines() -> tuple[Any, Any]:
    global _sentiment_pipeline, _emotion_pipeline
    if _sentiment_pipeline is None or _emotion_pipeline is None:
        with _model_lock:
            if _sentiment_pipeline is None or _emotion_pipeline is None:
                from transformers import pipeline

                _sentiment_pipeline = pipeline(
                    "text-classification",
                    model=SENTIMENT_MODEL,
                    device=-1,
                )
                _emotion_pipeline = pipeline(
                    "text-classification",
                    model=EMOTION_MODEL,
                    device=-1,
                )
    return _sentiment_pipeline, _emotion_pipeline


def load_models() -> None:
    """Load the model weights before the API starts accepting requests."""
    _get_pipelines()


def _top_prediction(predictions: Any) -> tuple[str, float]:
    if isinstance(predictions, dict):
        predictions = [predictions]
    elif predictions and isinstance(predictions[0], list):
        predictions = predictions[0]
    if not predictions:
        raise RuntimeError("The local classifier returned no predictions.")
    prediction = max(predictions, key=lambda item: item["score"])
    return str(prediction["label"]).lower(), float(prediction["score"])


def classify_text(text: str) -> ClassificationResponse:
    """Classify text using locally-run Hugging Face sentiment and emotion models."""
    sentiment_model, emotion_model = _get_pipelines()
    sentiment_label, sentiment_score = _top_prediction(
        sentiment_model(text, truncation=True, max_length=512, top_k=1)
    )
    emotion_label, emotion_score = _top_prediction(
        emotion_model(text, truncation=True, max_length=512, top_k=None)
    )

    if sentiment_label not in {"positive", "negative", "neutral"}:
        raise RuntimeError(
            f"The sentiment model returned an unsupported label: {sentiment_label}"
        )
    if emotion_label not in _EMOTION_LABELS:
        raise RuntimeError(
            f"The emotion model returned an unsupported label: {emotion_label}"
        )

    emotion = _EMOTION_LABELS[emotion_label]
    confidence = min(sentiment_score, emotion_score)
    explanation = (
        f"The sentiment model predicted {sentiment_label} "
        f"({sentiment_score:.0%} confidence); the emotion model predicted "
        f"{emotion} ({emotion_score:.0%} confidence)."
    )
    return ClassificationResponse(
        sentiment=sentiment_label,
        emotion=emotion,
        confidence_score=confidence,
        explanation=explanation,
    )
