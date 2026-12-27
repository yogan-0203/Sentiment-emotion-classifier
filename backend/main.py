from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    from routes import router
    from processing_layer import process_text
    from baseline import analyze_baseline
    from local_classifier import classify_text, load_models
except ImportError:
    from backend.routes import router
    from backend.processing_layer import process_text
    from backend.baseline import analyze_baseline
    from backend.local_classifier import classify_text, load_models


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(title="SentimentLab", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


def main() -> None:
    raw_text = input("Enter text to classify: ")

    processing_result = process_text(raw_text)

    if not processing_result.is_valid:
        print(f"Invalid input: {processing_result.error_message}")
        return

    processed_text = processing_result.processed_text

    baseline_result = analyze_baseline(processed_text)

    try:
        classification = classify_text(processing_result.normalized_text)
    except Exception as e:
        print(f"Local model classification failed: {e}")
        return

    agreement = (
        classification.sentiment == baseline_result.vader_sentiment
    )

    print(f"Model sentiment: {classification.sentiment}")
    print(f"Model emotion: {classification.emotion}")
    print(f"Model confidence: {classification.confidence_score}")
    print(f"Model explanation: {classification.explanation}")
    print(f"VADER sentiment: {baseline_result.vader_sentiment}")
    print(f"VADER compound score: {baseline_result.compound_score}")
    print(f"Agreement: {agreement}")


if __name__ == "__main__":
    main()