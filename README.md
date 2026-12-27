# SentimentLab

SentimentLab classifies English text with two pretrained Hugging Face models running locally:

- Sentiment: [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
- Emotion: [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions)

The emotion model predicts GoEmotions categories; categories not present in its label set are mapped to the closest supported app label.

The backend also reports a VADER sentiment baseline. Classification does not call Gemini or another hosted LLM. The model weights are downloaded from Hugging Face when the backend starts for the first time and then reused from the local Hugging Face cache. An internet connection is needed for that initial download; subsequent inference runs locally on CPU. The API starts accepting requests after both models finish loading.

## Run locally

1. Create and activate a Python virtual environment, then install the backend dependencies:

   ```powershell
   $venv = Join-Path $env:LOCALAPPDATA "venvs\sentimentlab"
   py -m venv $venv
   & "$venv\Scripts\Activate.ps1"
   python -m pip install -r requirements.txt
   ```

2. Start the API from the repository root:

   ```powershell
   uvicorn backend.main:app --reload
   ```

   On the first start, the backend downloads both model checkpoints before it accepts requests, so allow extra time and disk space.

3. In a second terminal, install the frontend dependencies and start Vite:

   ```powershell
   npm install
   npm run dev
   ```

   Open the local URL printed by Vite.
