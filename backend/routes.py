from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

try:
    from processing_layer import MAX_LENGTH, process_text
    from baseline import analyze_baseline
    from local_classifier import classify_text
except ImportError:  # pragma: no cover - fallback for package-style import
    from backend.processing_layer import MAX_LENGTH, process_text
    from backend.baseline import analyze_baseline
    from backend.local_classifier import classify_text


router = APIRouter()


class ClassifyRequest(BaseModel):
    text: str


def _clean_for_response(wrapped_text: str) -> str:
    """Plain normalized text without <user_text> tags for the frontend."""
    text = wrapped_text.strip()
    if text.startswith("<user_text>"):
        text = text[len("<user_text>"):]
    if text.endswith("</user_text>"):
        text = text[: -len("</user_text>")]
    return text.strip()


@router.get("/health")
def health() -> dict:
    """Return backend status and config."""
    return {
        "service": "SentimentLab",
        "version": "2.0",
        "pipeline": "processing_layer -> local Hugging Face classifiers + VADER baseline",
        "model": "RoBERTa sentiment + GoEmotions + TweetEval irony",
        "mode": "Local pretrained classifiers",
        "baseline": "VADER",
        "input_language": "English",
        "max_input_length": MAX_LENGTH,
    }



@router.post("/classify")
def classify(payload: ClassifyRequest) -> dict:
    """Classify raw text with local Hugging Face models and a VADER baseline."""
    raw_text = payload.text

    # 1. Validate input (reject empty, whitespace-only, >2000 chars).
    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Input text is empty or whitespace-only.",
        )
    if len(raw_text) > MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Input text exceeds maximum length of {MAX_LENGTH}.",
        )

    # 2. Run process_text() to get normalized/cleaned text.
    try:
        result = process_text(raw_text)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Processing failed: {error}"
        ) from error
    if not result.is_valid:
        raise HTTPException(
            status_code=400,
            detail=result.error_message or "Invalid input.",
        )

    # Wrapped text (with tags) is internal-only for model/baseline calls.
    wrapped_text = result.processed_text
    # Plain normalized text (no tags) is what the frontend receives.
    clean_text = _clean_for_response(wrapped_text)

    # 3. VADER baseline on wrapped text (same input as Phase 1 main.py).
    try:
        baseline_result = analyze_baseline(wrapped_text)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Baseline failed: {error}"
        ) from error

    # 4. Run both pretrained classifiers locally.
    try:
        classification = classify_text(clean_text)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"Local Hugging Face model unavailable: {error}"
        ) from error

    # Keep the nested response contract consumed by the frontend.
    return {
        "text": clean_text,
        "model": {
            "sentiment": classification.sentiment,
            "emotion": classification.emotion,
            "confidence": classification.confidence_score,
            "reasoning": classification.explanation,
        },
        "vader": {
            "sentiment": baseline_result.vader_sentiment,
            "compound": baseline_result.compound_score,
        },
        "agreement": classification.sentiment == baseline_result.vader_sentiment,
    }