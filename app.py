"""
YouTube Video Summarizer
------------------------
Streamlit app that pulls a YouTube video's transcript (via youtube-transcript-api)
and summarizes it into a TL;DR, timestamped chapters, and key takeaways using
a free Groq-hosted LLM (OpenAI-compatible API, no cost).

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import json
import os
import re
from dataclasses import dataclass

import streamlit as st
from openai import OpenAI
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

st.set_page_config(page_title="YouTube Summarizer", page_icon="🎬", layout="centered")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_OPTIONS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
MAX_TRANSCRIPT_CHARS = 9000  # keep prompt size reasonable


@dataclass
class TranscriptEntry:
    text: str
    start: float  # seconds


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def extract_video_id(url: str) -> str | None:
    """Pull an 11-character YouTube video ID out of common URL shapes."""
    patterns = [
        r"(?:youtube\.com/watch\?v=)([\w-]{11})",
        r"(?:youtu\.be/)([\w-]{11})",
        r"(?:youtube\.com/embed/)([\w-]{11})",
        r"(?:youtube\.com/shorts/)([\w-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    # Bare 11-char ID pasted directly
    if re.fullmatch(r"[\w-]{11}", url.strip()):
        return url.strip()
    return None


def seconds_to_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str, languages: tuple[str, ...] = ("en",)):
    """
    Fetch a transcript, preferring the requested languages but falling back
    to whatever is available (translating to English if possible).
    Returns a list of TranscriptEntry, or raises one of the youtube_transcript_api errors.
    """
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    try:
        transcript = transcript_list.find_transcript(list(languages))
    except NoTranscriptFound:
        # Fall back to the first available transcript, translated to English if possible
        transcript = next(iter(transcript_list))
        if transcript.is_translatable and transcript.language_code not in languages:
            transcript = transcript.translate("en")

    fetched = transcript.fetch()

    entries = []
    for item in fetched:
        # Newer versions of youtube-transcript-api return snippet objects;
        # older versions return plain dicts. Support both.
        if hasattr(item, "text"):
            entries.append(TranscriptEntry(text=item.text, start=item.start))
        else:
            entries.append(TranscriptEntry(text=item["text"], start=item["start"]))
    return entries


def transcript_to_prompt_text(entries: list[TranscriptEntry]) -> str:
    lines = [f"[{seconds_to_timestamp(e.start)}] {e.text}" for e in entries]
    text = "\n".join(lines)
    return text[:MAX_TRANSCRIPT_CHARS]


def summarize(client: OpenAI, model: str, title: str, entries: list[TranscriptEntry]) -> dict:
    transcript_text = transcript_to_prompt_text(entries)

    prompt = f"""You are summarizing a YouTube video transcript.

Video title: {title or "(unknown)"}

Respond with ONLY a raw JSON object (no markdown fences, no preamble) matching exactly this schema:
{{
  "tldr": "one or two sentence summary, under 40 words",
  "chapters": [
    {{"timestamp": "mm:ss or h:mm:ss matching a timestamp from the transcript", "title": "short chapter title", "description": "one sentence, under 20 words"}}
  ],
  "takeaways": ["short standalone insight", "..."]
}}

Produce 4 to 8 chapters spread across the full duration of the transcript (not clustered at the start),
and 3 to 6 takeaways. Use timestamps in the exact format they appear in the transcript below.

Transcript:
{transcript_text}"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
        max_completion_tokens=1024,
    )
    return json.loads(response.choices[0].message.content)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Free at console.groq.com. Set GROQ_API_KEY as an env var to skip this.",
    )
    model = st.selectbox("Model", MODEL_OPTIONS, index=0)
    preferred_lang = st.text_input("Preferred transcript language code", value="en")
    st.caption("Falls back automatically to another available language if needed.")

# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------

st.title("🎬 YouTube Video Summarizer")
st.caption("Paste a link. Get a TL;DR, timestamped chapters, and key takeaways.")

url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=…")
go = st.button("Summarize", type="primary", use_container_width=True)

if go:
    if not api_key:
        st.error("Add your Groq API key in the sidebar first (free at console.groq.com).")
        st.stop()

    video_id = extract_video_id(url)
    if not video_id:
        st.error("That doesn't look like a valid YouTube URL or video ID.")
        st.stop()

    watch_url = f"https://www.youtube.com/watch?v={video_id}"

    with st.spinner("Fetching transcript…"):
        try:
            entries = fetch_transcript(video_id, languages=(preferred_lang, "en"))
        except TranscriptsDisabled:
            st.error("This video has captions/transcripts disabled — nothing to summarize.")
            st.stop()
        except VideoUnavailable:
            st.error("That video is unavailable (private, deleted, or region-locked).")
            st.stop()
        except NoTranscriptFound:
            st.error("No transcript could be found for this video in any language.")
            st.stop()
        except Exception as e:
            st.error(f"Couldn't fetch the transcript: {e}")
            st.stop()

    st.video(watch_url)

    full_length = len("\n".join(f"[{seconds_to_timestamp(e.start)}] {e.text}" for e in entries))
    if full_length > MAX_TRANSCRIPT_CHARS:
        st.caption(
            f"⚠️ This video's transcript is long — only the first ~{MAX_TRANSCRIPT_CHARS:,} characters "
            "were sent to the model (Groq's free tier caps request size). The summary covers the "
            "beginning of the video most reliably."
        )

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    with st.spinner(f"Summarizing with {model}…"):
        try:
            summary = summarize(client, model, title=url, entries=entries)
        except Exception as e:
            st.error(f"Summarization failed: {e}")
            st.stop()

    st.subheader("TL;DR")
    st.info(summary.get("tldr", ""))

    st.subheader("Chapters")
    for ch in summary.get("chapters", []):
        ts = ch.get("timestamp", "")
        cols = st.columns([1, 5])
        with cols[0]:
            st.markdown(f"**`{ts}`**")
        with cols[1]:
            st.markdown(f"**{ch.get('title', '')}**  \n{ch.get('description', '')}")

    st.subheader("Key takeaways")
    for t in summary.get("takeaways", []):
        st.markdown(f"- {t}")

    with st.expander("Show raw transcript"):
        st.text(transcript_to_prompt_text(entries))

    # Downloadable summary
    lines = [summary.get("tldr", ""), "", "Chapters:"]
    lines += [f"{c['timestamp']}  {c['title']} — {c['description']}" for c in summary.get("chapters", [])]
    lines += ["", "Key takeaways:"]
    lines += [f"- {t}" for t in summary.get("takeaways", [])]
    st.download_button(
        "Download summary (.txt)",
        data="\n".join(lines),
        file_name=f"summary_{video_id}.txt",
        mime="text/plain",
    )