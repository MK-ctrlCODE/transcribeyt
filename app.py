import io
import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from pydub import AudioSegment
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

# Optional imports with safe fallbacks
try:
    import noisereduce as nr  # Basic noise reduction
except Exception:  # pragma: no cover
    nr = None

try:
    from faster_whisper import WhisperModel  # Local Whisper (CTranslate2) – lighter & faster on CPU
except Exception as e:  # pragma: no cover
    WhisperModel = None

try:
    import yt_dlp  # For YouTube audio fallback if captions are not available
except Exception:  # pragma: no cover
    yt_dlp = None

try:
    from textblob import TextBlob  # Simple spell-check/post-processing
except Exception:  # pragma: no cover
    TextBlob = None


# ----------------------------
# Utility dataclasses
# ----------------------------
@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str


# ----------------------------
# Helper functions
# ----------------------------
def extract_video_id(youtube_url: str) -> Optional[str]:
    """Extract YouTube video ID from typical URL formats."""
    if not youtube_url:
        return None
    # Common patterns
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",  # https://www.youtube.com/watch?v=VIDEO_ID
        r"youtu\.be\/([0-9A-Za-z_-]{11})",  # https://youtu.be/VIDEO_ID
        r"youtube\.com\/shorts\/([0-9A-Za-z_-]{11})",  # shorts
    ]
    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    return None


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds to SRT timestamp (HH:MM:SS,mmm)."""
    if seconds < 0:
        seconds = 0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_display(seconds: float) -> str:
    """Format seconds to display timestamp (M:SS)."""
    if seconds < 0:
        seconds = 0
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}:{secs:02d}"


def yt_transcript_to_segments(items: List[Dict]) -> List[TranscriptSegment]:
    segments: List[TranscriptSegment] = []
    for i, item in enumerate(items, start=1):
        start = float(item.get("start", 0.0))
        duration = float(item.get("duration", 0.0))
        text = (item.get("text") or "").replace("\n", " ").strip()
        end = start + duration if duration else start + 0.1
        segments.append(TranscriptSegment(index=i, start=start, end=end, text=text))
    return segments


def segments_to_text(segments: List[TranscriptSegment]) -> str:
    """Convert segments to text with timestamp format [start - end]"""
    lines = []
    for seg in segments:
        start_time = format_timestamp_display(seg.start)
        end_time = format_timestamp_display(seg.end)
        timestamp = f"[{start_time} - {end_time}]"
        lines.append(f"{timestamp} {seg.text}")
    return "\n".join(lines).strip()


def segments_to_srt(segments: List[TranscriptSegment]) -> str:
    srt_lines: List[str] = []
    for seg in segments:
        start_ts = format_timestamp_srt(seg.start)
        end_ts = format_timestamp_srt(seg.end)
        srt_lines.append(str(seg.index))
        srt_lines.append(f"{start_ts} --> {end_ts}")
        srt_lines.append(seg.text)
        srt_lines.append("")
    return "\n".join(srt_lines).strip() + "\n"


def segments_to_json(segments: List[TranscriptSegment]) -> str:
    payload = [
        {"index": s.index, "start": s.start, "end": s.end, "text": s.text}
        for s in segments
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def fetch_official_captions(video_id: str, preferred_langs: List[str]) -> Optional[List[TranscriptSegment]]:
    """
    Attempt to fetch official captions from YouTube.

    Note: The official YouTube Data API v3 requires OAuth to download caption tracks for videos
    you own. For public third-party videos, we use youtube_transcript_api (free, official endpoints)
    which can fetch both human and auto-generated transcripts without paid APIs.
    """
    try:
        # Try exact languages first
        try:
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=preferred_langs)
            return yt_transcript_to_segments(transcript)
        except NoTranscriptFound:
            # Try translated to English as a fallback
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])  # may raise
            return yt_transcript_to_segments(transcript)
    except (TranscriptsDisabled, NoTranscriptFound):
        return None
    except Exception:
        return None


def ensure_ffmpeg_present() -> bool:
    """Check if ffmpeg is available on PATH for pydub/yt-dlp postprocessing."""
    from shutil import which

    return which("ffmpeg") is not None


def normalize_audio(audio: AudioSegment, target_dbfs: float = -20.0) -> AudioSegment:
    """Normalize audio loudness to target dBFS."""
    change_in_dBFS = target_dbfs - audio.dBFS
    return audio.apply_gain(change_in_dBFS)


def reduce_noise_basic(audio: AudioSegment) -> AudioSegment:
    """Optional basic noise reduction using noisereduce on mono signal."""
    if nr is None:
        return audio

    sample_rate = audio.frame_rate
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    if audio.channels > 1:
        samples = samples.reshape((-1, audio.channels))
        samples = samples.mean(axis=1)
    # Normalize to [-1, 1]
    samples = samples / (2 ** (8 * audio.sample_width - 1))

    # Use first 0.5s as noise profile if available
    noise_profile = samples[: int(0.5 * sample_rate)] if len(samples) > int(0.5 * sample_rate) else samples
    try:
        reduced = nr.reduce_noise(y=samples, y_noise=noise_profile, sr=sample_rate)
    except Exception:
        return audio

    # Back to int16
    reduced_int16 = np.clip(reduced * 32767.0, -32768, 32767).astype(np.int16)
    processed = AudioSegment(
        reduced_int16.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1,
    )
    return processed


def preprocess_audio_file(input_path: str, do_noise_reduction: bool = True) -> str:
    """
    Load, normalize, optional denoise, convert to mono 16k WAV. Returns path to processed temp WAV.
    Requires ffmpeg installed for decoding via pydub.
    """
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)
    audio = normalize_audio(audio, target_dbfs=-20.0)
    if do_noise_reduction:
        audio = reduce_noise_basic(audio)

    tmp_wav = os.path.join(tempfile.gettempdir(), f"preprocessed_{uuid.uuid4().hex}.wav")
    audio.export(tmp_wav, format="wav")
    return tmp_wav


def transcribe_with_whisper(
    audio_path: str,
    model_size: str = "large-v3",
    language: Optional[str] = None,
    progress_cb=None,
) -> List[TranscriptSegment]:
    """Transcribe using faster-whisper locally. Returns list of TranscriptSegment."""
    if WhisperModel is None:
        raise RuntimeError(
            "faster-whisper is not installed. Please install dependencies from requirements.txt."
        )

    # Initialize model
    if progress_cb:
        progress_cb(0.1, "Loading Whisper model (first run may download the model)")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    # Transcribe
    if progress_cb:
        progress_cb(0.4, "Transcribing audio with Whisper...")
    segments_iter, info = model.transcribe(
        audio_path,
        beam_size=5,
        vad_filter=True,
        language=language,
    )

    segments: List[TranscriptSegment] = []
    t0 = time.time()
    for i, seg in enumerate(segments_iter, start=1):
        segments.append(
            TranscriptSegment(
                index=i,
                start=float(seg.start or 0.0),
                end=float(seg.end or (seg.start or 0.0) + 0.1),
                text=(seg.text or "").strip(),
            )
        )
        # lightweight progress pulse
        if progress_cb and (i % 10 == 0 or time.time() - t0 > 1.5):
            t0 = time.time()
            progress_cb(min(0.9, 0.4 + i * 0.01), f"Decoding... processed ~{i} segments")

    if progress_cb:
        progress_cb(0.98, "Finalizing outputs")
    return segments


def download_youtube_audio(youtube_url: str) -> Optional[str]:
    """Download best audio from YouTube to WAV using yt-dlp (requires ffmpeg). Returns path or None."""
    if yt_dlp is None:
        return None
    if not ensure_ffmpeg_present():
        return None

    tmp_dir = tempfile.gettempdir()
    outtmpl = os.path.join(tmp_dir, f"yt_{uuid.uuid4().hex}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "quiet": True,
        "noprogress": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=True)
            wav_path = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
        return wav_path if os.path.exists(wav_path) else None
    except Exception:
        return None


def apply_spellcheck(text: str) -> str:
    """Minor spell-check using TextBlob if available."""
    if TextBlob is None or not text:
        return text
    try:
        # Run on chunks to avoid huge memory/time cost
        sentences = re.split(r"(?<=[.!?])\s+", text)
        corrected_sentences: List[str] = []
        for sent in sentences:
            if not sent.strip():
                continue
            blob = TextBlob(sent)
            corrected_sentences.append(str(blob.correct()))
        return " ".join(corrected_sentences)
    except Exception:
        return text


# Very lightweight auto-punctuation (heuristic)
def simple_autopunctuate(text: str) -> str:
    if not text:
        return text
    # If punctuation already present, just tidy capitalization
    if re.search(r"[.!?]", text):
        def cap(match):
            s = match.group(0)
            return s[:-1] + s[-1].upper()
        # Capitalize first letter of the text
        text = text[:1].upper() + text[1:]
        # Capitalize letter after ., !, ? followed by space
        return re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)

    # Otherwise, group words into sentence-like chunks
    words = text.split()
    if not words:
        return text
    sentences: List[str] = []
    chunk: List[str] = []
    target_len = 18
    for word in words:
        chunk.append(word)
        if len(chunk) >= target_len:
            s = " ".join(chunk).strip()
            if s:
                s = s[:1].upper() + s[1:]
                sentences.append(s)
            chunk = []
    if chunk:
        s = " ".join(chunk).strip()
        if s:
            s = s[:1].upper() + s[1:]
            sentences.append(s)
    return (". ".join(sentences).strip() + ".") if sentences else text


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Transcriptyt - Zero-cost Transcription", page_icon="🎙️", layout="centered")

# Minimal styling / dark mode friendly tweaks
st.markdown(
    """
    <style>
    .small { font-size: 0.85rem; opacity: 0.85; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎙️ Transcriptyt – Zero-cost Transcription MVP")
st.caption("YouTube captions when available, otherwise local Whisper on CPU. All free-tier.")


# Sidebar options
with st.sidebar:
    st.header("Settings")
    st.markdown(
        "This app uses official YouTube transcripts when available, then falls back to local Whisper."
    )
    preferred_langs = st.multiselect(
        "Preferred caption languages (YouTube)",
        options=["en", "en-US", "en-GB", "hi", "es", "fr", "de", "pt", "ru", "ja", "ko", "ar"],
        default=["en", "en-US", "en-GB"],
    )

    st.subheader("Whisper Options")
    
    # Quick start option
    quick_start = st.checkbox("🚀 Quick Start (use tiny model)", value=False, 
                             help="Use the fastest model for quick testing")
    
    if quick_start:
        whisper_model = "tiny"
        st.info("Using tiny model for fastest processing (~39MB download)")
    else:
        whisper_model = st.selectbox(
            "Model size",
            options=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
            index=2,  # Default to "small" instead of "large-v3"
            help="Tiny/Base = fastest, Large = best quality but slower. Runs on CPU with int8.",
        )
    whisper_lang = st.text_input(
        "Force language (optional)",
        help="e.g., 'en'. Leave empty to auto-detect.",
    )
    do_noise_reduction = st.checkbox("Basic noise reduction (free)", value=True)
    do_autopunct = st.checkbox("Auto-punctuation (simple heuristic)", value=False)
    do_spellcheck = st.checkbox("Minor spell-check (TextBlob)", value=False)
    max_file_mb = st.slider("Max upload size (MB)", min_value=50, max_value=1000, value=300, step=50)

    st.markdown(
        """
        <div class="small">
        Notes:
        <ul>
          <li>YouTube Data API cannot download captions for arbitrary public videos with only an API key. This app uses the official transcript endpoint via free libraries instead.</li>
          <li>For Whisper and audio conversion, you need FFmpeg installed on your system.</li>
          <li><strong>Model sizes:</strong> Tiny (~39MB), Base (~74MB), Small (~244MB), Medium (~769MB), Large (~1550MB)</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.subheader("1) Input")
tab1, tab2 = st.tabs(["YouTube URL", "Upload Audio/Video"])

result_segments: Optional[List[TranscriptSegment]] = None
source_label: Optional[str] = None
raw_text: Optional[str] = None
current_video_id: Optional[str] = None


with tab1:
    youtube_url = st.text_input("Paste YouTube URL")
    yt_api_key = st.text_input(
        "YouTube API Key (optional, not required for transcripts)",
        value="AIzaSyDcjJhDjjz0lwkpgcX-3e6RmJgl7HSimeo",
        type="password",
        help="Provided by you; not required for transcript retrieval.",
    )
    run_btn_yt = st.button("Transcribe YouTube")

    if run_btn_yt and youtube_url:
        video_id = extract_video_id(youtube_url)
        if not video_id:
            st.error("Could not parse a valid YouTube video ID from the URL.")
        else:
            current_video_id = video_id  # Store the video ID for filename generation
            progress = st.progress(0)
            status = st.empty()
            progress.progress(0.05)
            status.info("Checking for official captions...")

            segments = fetch_official_captions(video_id, preferred_langs)

            if segments:
                source_label = "YouTube Captions"
                result_segments = segments
                progress.progress(0.6)
                status.success("Found official/auto-generated captions.")
                time.sleep(0.3)
                progress.progress(1.0)
            else:
                status.warning("No captions found. Falling back to local Whisper...")
                progress.progress(0.2)

                if yt_dlp is None:
                    st.error(
                        "yt-dlp is not installed. Please install it to allow audio download for Whisper fallback."
                    )
                elif not ensure_ffmpeg_present():
                    st.error("FFmpeg not found on PATH. Install FFmpeg to enable audio download/processing.")
                else:
                    status.info("Downloading YouTube audio (best available)...")
                    wav_path = download_youtube_audio(youtube_url)
                    if not wav_path:
                        st.error("Failed to download audio for Whisper fallback.")
                    else:
                        progress.progress(0.35)
                        status.info("Preprocessing audio (normalize, optional denoise)...")
                        preprocessed = preprocess_audio_file(wav_path, do_noise_reduction=do_noise_reduction)

                        def cb(p, msg):
                            progress.progress(min(max(p, 0.0), 1.0))
                            status.info(msg)

                        try:
                            segments = transcribe_with_whisper(
                                preprocessed,
                                model_size=whisper_model,
                                language=(whisper_lang or None),
                                progress_cb=cb,
                            )
                            result_segments = segments
                            source_label = f"Local Whisper ({whisper_model})"
                            progress.progress(1.0)
                            status.success("Transcription complete.")
                        except Exception as e:
                            st.error(f"Whisper transcription failed: {e}")


with tab2:
    uploaded = st.file_uploader(
        "Upload audio/video file",
        type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "mp4", "mov", "mkv"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        size_mb = (uploaded.size or 0) / (1024 * 1024)
        st.caption(f"File size: {size_mb:.2f} MB")
        if size_mb > max_file_mb:
            st.error(f"File exceeds limit of {max_file_mb} MB. Please upload a smaller file.")

    run_btn_ul = st.button("Transcribe Upload")

    if run_btn_ul:
        if uploaded is None:
            st.error("Please upload a file first.")
        elif not ensure_ffmpeg_present():
            st.error("FFmpeg not found on PATH. Install FFmpeg to enable decoding/processing.")
        else:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp.flush()
                tmp_path = tmp.name

            progress = st.progress(0)
            status = st.empty()
            progress.progress(0.1)
            status.info("Preprocessing audio (normalize, optional denoise)...")
            processed_path = preprocess_audio_file(tmp_path, do_noise_reduction=do_noise_reduction)

            def cb(p, msg):
                progress.progress(min(max(p, 0.0), 1.0))
                status.info(msg)

            try:
                segments = transcribe_with_whisper(
                    processed_path,
                    model_size=whisper_model,
                    language=(whisper_lang or None),
                    progress_cb=cb,
                )
                result_segments = segments
                source_label = f"Local Whisper ({whisper_model})"
                progress.progress(1.0)
                status.success("Transcription complete.")
            except Exception as e:
                st.error(f"Whisper transcription failed: {e}")


# ----------------------------
# Post-processing + Outputs
# ----------------------------
if result_segments:
    st.subheader("2) Post-processing (optional)")
    text_output = segments_to_text(result_segments)

    if do_autopunct:
        with st.spinner("Applying simple auto-punctuation..."):
            text_output = simple_autopunctuate(text_output)

    if do_spellcheck:
        with st.spinner("Applying minor spell-check (TextBlob)..."):
            text_output = apply_spellcheck(text_output)

    # Rebuild segments text if spellcheck changed content (keeps times stable)
    # For simplicity, do not re-align text; provide corrected full text separately.
    st.subheader("3) Transcript")
    st.caption(f"Source: {source_label}")
    st.text_area("Transcript (editable)", value=text_output, height=300)

    # Prepare formats
    srt_output = segments_to_srt(result_segments)
    json_output = segments_to_json(result_segments)
    txt_bytes = text_output.encode("utf-8")
    srt_bytes = srt_output.encode("utf-8")
    json_bytes = json_output.encode("utf-8")

    # Generate filename with video ID if available
    if current_video_id:
        base_filename = f"transcript-{current_video_id}"
    else:
        base_filename = "transcript"

    st.subheader("4) Download")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("⬇️ Download TXT", data=txt_bytes, file_name=f"{base_filename}.txt", mime="text/plain")
    with c2:
        st.download_button("⬇️ Download SRT", data=srt_bytes, file_name=f"{base_filename}.srt", mime="application/x-subrip")
    with c3:
        st.download_button("⬇️ Download JSON", data=json_bytes, file_name=f"{base_filename}.json", mime="application/json")

    st.markdown(
        """
        <div class="small">
        Tip: If the YouTube caption source lacked punctuation, enable spell-check next time or use Whisper fallback for better punctuation.
        </div>
        """,
        unsafe_allow_html=True,
    )


st.divider()
st.subheader("Local Deployment")
st.markdown(
    """
    1. Install FFmpeg and ensure it's on your PATH.
       - Windows: download from `https://www.gyan.dev/ffmpeg/builds/` and add `bin` to PATH.
    2. Create a virtual environment (recommended) and activate it.
    3. Install Python dependencies: `pip install -r requirements.txt`
    4. Run the app: `streamlit run app.py`

    Notes:
    - First Whisper run will download the selected model (39MB-1.5GB depending on size). This is one-time.
    - Models are cached locally, so subsequent runs will be much faster.
    - You can reduce memory/CPU by selecting a smaller model in the sidebar.
    - YouTube API key is optional here; transcript retrieval uses free endpoints.
    """
)


