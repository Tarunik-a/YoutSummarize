# YouTube Video Summarizer

Paste a YouTube link, get a TL;DR, timestamped chapters, and key takeaways —
powered by `youtube-transcript-api` for the transcript and an OpenAI model for the summary.

## Setup

```bash
pip install -r requirements.txt
```

Set your API key as an environment variable (recommended) or paste it into the sidebar each run:

```bash
export OPENAI_API_KEY=sk-...
```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Notes

- **Transcripts only work for videos with captions** (auto-generated or manual). If a video has
  captions disabled, the app will tell you rather than fail silently.
- The app tries your preferred language first, then falls back to any available transcript
  (translating to English if the source track supports it).
- Swap the model in the sidebar — `gpt-4o-mini` is fastest/cheapest, `gpt-4o` gives higher-quality
  summaries for long or technical videos.
- Transcript length is capped (~18k characters) before it's sent to the model, to keep prompt size
  and cost reasonable on very long videos. Adjust `MAX_TRANSCRIPT_CHARS` in `app.py` if you need more.
