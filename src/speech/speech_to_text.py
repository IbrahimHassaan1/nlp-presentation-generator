"""
speech_to_text.py
-----------------
Converts audio files to text using OpenAI Whisper.
Supports: .wav, .mp3, .m4a, .flac
"""

import os
import warnings
warnings.filterwarnings("ignore")


def transcribe_audio(audio_path: str, model_size: str = "base") -> str:
    """
    Convert speech to text using Whisper.

    Args:
        audio_path (str): Path to the audio file.
        model_size (str): Whisper model size — 'tiny', 'base', 'small', 'medium', 'large'.
                          Use 'base' for speed, 'medium' for accuracy.

    Returns:
        str: Transcribed text from the audio.
    """
    try:
        import whisper
    except ImportError:
        raise ImportError("Whisper not installed. Run: pip install openai-whisper")

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print(f"[STT] Loading Whisper model: {model_size}")
    model = whisper.load_model(model_size)

    print(f"[STT] Transcribing: {audio_path}")
    result = model.transcribe(audio_path)

    text = result["text"].strip()
    print(f"[STT] Done. ({len(text.split())} words transcribed)")
    return text


def transcribe_from_text(text: str) -> str:
    """
    Bypass for testing: returns text as-is (use when no audio is available).

    Args:
        text (str): Input text to use directly as transcript.

    Returns:
        str: The same text.
    """
    print("[STT] Using pre-supplied text (no audio transcription).")
    return text.strip()
