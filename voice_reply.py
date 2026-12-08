import sys
from pathlib import Path

from TTS.api import TTS

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    model.tts_to_file(
        text=sys.argv[1],
        speaker_wav=str(ROOT / "ashok_voice.wav"),
        language="en",
        file_path=sys.argv[2],
    )