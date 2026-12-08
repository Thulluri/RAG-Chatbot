from pathlib import Path

import streamlit as st

voice_path = Path(__file__).resolve().parent / "ashok_voice.wav"

st.title("Record your voice")
st.write("Record 15–30 seconds of yourself speaking clearly.")

recording = st.audio_input("Record your voice")

if recording is not None:
    audio_bytes = recording.getvalue()
    st.audio(audio_bytes, format="audio/wav")

    if st.button("Save as ashok_voice.wav"):
        voice_path.write_bytes(audio_bytes)
        st.success(f"Saved to {voice_path}")