import io
import os
import sys
import platform
import subprocess
import shutil
from pathlib import Path
import re
from typing import Optional, Tuple

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import SUPPORTED_LANGUAGES

# Language code mapping for Google Speech Recognition & gTTS
VOICE_LANG_MAP = {
    "en": {"stt": "en-IN", "tts": "en"},
    "hi": {"stt": "hi-IN", "tts": "hi"},
    "te": {"stt": "te-IN", "tts": "te"},
    "ta": {"stt": "ta-IN", "tts": "ta"},
    "bn": {"stt": "bn-IN", "tts": "bn"},
    "mr": {"stt": "mr-IN", "tts": "mr"},
    "gu": {"stt": "gu-IN", "tts": "gu"},
    "kn": {"stt": "kn-IN", "tts": "kn"}
}

def _patch_flac_converter():
    """
    Ensure speech_recognition can find and execute FLAC on all platforms,
    especially Windows ARM64 / aarch64 which runs flac-win32.exe under emulation.
    """
    try:
        import speech_recognition.audio as sr_audio
        original_get_flac_converter = getattr(sr_audio, "get_flac_converter", None)

        def robust_get_flac_converter():
            # 1. Try default resolver first
            if original_get_flac_converter:
                try:
                    res = original_get_flac_converter()
                    if res and os.path.exists(res):
                        return res
                except OSError:
                    pass

            # 2. Check system PATH for flac or flac.exe
            system_flac = shutil.which("flac") or shutil.which("flac.exe")
            if system_flac and os.path.exists(system_flac):
                return system_flac

            # 3. Fallback to bundled binaries in speech_recognition package directory
            base_path = os.path.dirname(os.path.abspath(sr_audio.__file__))
            if platform.system() == "Windows":
                win_flac = os.path.join(base_path, "flac-win32.exe")
                if os.path.exists(win_flac):
                    return win_flac
            elif platform.system() == "Darwin":
                mac_flac = os.path.join(base_path, "flac-mac")
                if os.path.exists(mac_flac):
                    return mac_flac
            else:
                for cand in ["flac-linux-x86_64", "flac-linux-x86"]:
                    linux_flac = os.path.join(base_path, cand)
                    if os.path.exists(linux_flac):
                        return linux_flac

            raise OSError(
                "FLAC conversion utility not found. Please ensure microphone access and standard WAV audio format."
            )

        sr_audio.get_flac_converter = robust_get_flac_converter
    except Exception as e:
        print(f"[Warning] Could not patch SpeechRecognition FLAC converter: {e}")

# Apply patch immediately on import
_patch_flac_converter()

def transcribe_audio_bytes(audio_bytes: bytes, target_lang: str = "en") -> Tuple[Optional[str], Optional[str]]:
    """
    Transcribes raw audio bytes (WAV) into text using SpeechRecognition / Google STT API.
    Returns (transcribed_text, error_message).
    """
    if not audio_bytes or len(audio_bytes) < 100:
        return None, "No valid audio recorded. Please hold the mic and speak clearly."

    lang_code = VOICE_LANG_MAP.get(target_lang, VOICE_LANG_MAP["en"])["stt"]

    try:
        import speech_recognition as sr
        # Re-ensure patch is active
        _patch_flac_converter()

        recognizer = sr.Recognizer()
        
        # Wrap bytes in BytesIO
        audio_file = io.BytesIO(audio_bytes)
        with sr.AudioFile(audio_file) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.1)
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language=lang_code)
            if text and text.strip():
                return text.strip(), None
            return None, "Could not detect clear speech. Please try speaking again."
    except sr.UnknownValueError:
        return None, "Could not clearly understand the audio. Please speak closer to your microphone."
    except sr.RequestError as e:
        return None, f"Speech recognition service temporarily unavailable: {e}"
    except Exception as e:
        return None, f"Audio processing note: {e}. Please ensure microphone access is granted."

def generate_speech_audio(text: str, target_lang: str = "en") -> Optional[bytes]:
    """
    Synthesizes text into high-quality speech audio bytes (MP3) using gTTS.
    """
    if not text or not text.strip():
        return None

    # Clean markdown and formatting from text before speech
    clean_text = re.sub(r'[#*`_\[\]()>-]', '', text)
    clean_text = re.sub(r'\n+', '. ', clean_text).strip()
    
    # Shorten for speech synthesis to first ~300 chars / key points to prevent audio lag
    if len(clean_text) > 400:
        clean_text = clean_text[:400] + "..."

    tts_lang = VOICE_LANG_MAP.get(target_lang, VOICE_LANG_MAP["en"])["tts"]

    try:
        from gtts import gTTS
        tts = gTTS(text=clean_text, lang=tts_lang, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception as e:
        print(f"[Warning] Text-to-speech generation error: {e}")
        return None

