import os
import re
import tempfile
from datetime import datetime
import dill
import numpy as np
import pandas as pd
import streamlit as st
import speech_recognition as sr
from gtts import gTTS

# ---------------------------------------------------------
# 1. PAGE CONFIG & STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="WeatherGPT Lite",
    page_icon="🌦️",
    layout="wide"
)

st.markdown("""
<style>
    .banner {
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .banner h1 { margin: 0; font-size: 1.8rem; }
    .banner p { margin: 0.3rem 0 0; color: #dbeafe; font-size: 0.95rem; }
</style>
<div class="banner">
    <h1>🌦️ WeatherGPT Lite — Conversational Weather Q&A Assistant</h1>
    <p>Plain-language district weather retrieval, historical lookup &amp; next-day ML forecasting for citizens and disaster managers.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. LOAD SERIALIZED BACKEND & BIND GLOBALS
# ---------------------------------------------------------
@st.cache_resource
def load_backend():
    with open("weather_backend.pkl", "rb") as f:
        data = dill.load(f)

    shared_globals = {
        "os": os,
        "re": re,
        "datetime": datetime,
        "pd": pd,
        "np": np,
        **data
    }
    for obj in data.values():
        if callable(obj) and hasattr(obj, "__globals__"):
            obj.__globals__.update(shared_globals)

    return data

backend = load_backend()
chatbot_response = backend["chatbot_response"]
get_weather_data = backend["get_weather_data"]
predict_tomorrow = backend["predict_tomorrow"]
cities_df = backend["cities_df"]
weather_df = backend["weather_df"]

available_cities = sorted(cities_df["city"].unique().tolist())

# ---------------------------------------------------------
# 3. VOICE HELPERS (STT & TTS)
# ---------------------------------------------------------
def transcribe_audio(audio_bytes):
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.energy_threshold = 150

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
        tmp_wav.write(audio_bytes.getvalue())
        tmp_path = tmp_wav.name
    try:
        with sr.AudioFile(tmp_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data, language="en-IN")
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        st.error(f"Google Speech API unreachable from Colab: {e}")
        return None
    except Exception as e:
        st.warning(f"Voice error: {e}")
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def text_to_speech_bytes(text):
    clean_text = (
        text.replace("°C", " degrees Celsius")
        .replace("mm", " millimeters")
        .replace("km/h", " kilometers per hour")
    )
    tts = gTTS(text=clean_text, lang="en")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_mp3:
        tts.save(tmp_mp3.name)
        tmp_path = tmp_mp3.name
    with open(tmp_path, "rb") as f:
        audio_data = f.read()
    os.remove(tmp_path)
    return audio_data

# ---------------------------------------------------------
# 4. SIDEBAR: CONTROLS, VOICE INPUT & QUICK SNAPSHOT
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Assistant Controls")
    enable_tts = st.toggle("🔊 Read answers aloud (gTTS)", value=False)

    st.divider()
    st.subheader("🎙️ Ask by Voice")
    audio_input = st.audio_input("Record a weather question")

    st.divider()
    st.subheader("📍 Quick District Snapshot")
    selected_city = st.selectbox("Choose City / District", available_cities)
    if st.button("View Latest & Tomorrow Forecast", use_container_width=True):
        st.session_state["snapshot_city"] = selected_city

    if "snapshot_city" in st.session_state:
        c = st.session_state["snapshot_city"]
        with st.expander(f"Report: {c}", expanded=True):
            st.text(get_weather_data(c).strip())
            st.markdown("---")
            st.text(predict_tomorrow(c).strip())

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chat cleared! Ask me about temperature, rainfall, humidity, wind, past dates, or tomorrow's forecast."
            }
        ]
        st.rerun()

# ---------------------------------------------------------
# 5. MAIN CHAT INTERFACE & SAMPLE PROMPTS
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am **WeatherGPT Lite**. Ask me plain-language questions like *'Will it rain in Mumbai tomorrow?'* or *'What was the maximum temperature in Pune?'*"
        }
    ]

st.caption("💡 Try a sample question:")
sample_questions = [
    "Will it rain in Delhi tomorrow?",
    "What is the temperature in Mumbai?",
    "How windy was Chennai on 2025-01-10?",
    "What was the humidity in Pune on 2024-08-20?",
    "Give me the complete weather report for Jaipur."
]

cols = st.columns(len(sample_questions))
triggered_prompt = None
for idx, q in enumerate(sample_questions):
    if cols[idx].button(q, key=f"sample_{idx}", use_container_width=True):
        triggered_prompt = q

if audio_input is not None:
    audio_bytes = audio_input.getvalue()
    if len(audio_bytes) > 0 and st.session_state.get("last_audio") != audio_bytes:
        st.session_state["last_audio"] = audio_bytes
        with st.spinner("Transcribing voice command..."):
            spoken_text = transcribe_audio(audio_input)
        if spoken_text:
            st.toast(f"Heard: {spoken_text}", icon="🎙️")
            triggered_prompt = spoken_text
        else:
            st.warning("Audio captured, but speech wasn't clear. Speak closer to the mic and try again.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")

user_input = st.chat_input("Ask a weather question (e.g., 'Will it rain in my district tomorrow?')...")
final_prompt = triggered_prompt or user_input

if final_prompt:
    st.session_state.messages.append({"role": "user", "content": final_prompt})
    with st.chat_message("user"):
        st.markdown(final_prompt)

    bot_reply = chatbot_response(final_prompt)
    formatted_reply = bot_reply.strip().replace("\n", "  \n")
    audio_out = text_to_speech_bytes(bot_reply) if enable_tts else None

    st.session_state.messages.append({
        "role": "assistant",
        "content": formatted_reply,
        "audio": audio_out
    })
    with st.chat_message("assistant"):
        st.markdown(formatted_reply)
        if audio_out:
            st.audio(audio_out, format="audio/mp3")
