import streamlit as st
import joblib
import numpy as np
import librosa
import tensorflow_hub as hub

st.set_page_config(
    page_title="Smart Classroom Audio Intelligence",
    page_icon="🎧",
    layout="wide"
)

st.title("🎧 Smart Classroom Audio Intelligence")
st.write("AI-powered classroom sound recognition using YAMNet + XGBoost")

model = joblib.load("smart_classroom_audio_model.pkl")
encoder = joblib.load("label_encoder.pkl")

yamnet_model = hub.load(
    "https://tfhub.dev/google/yamnet/1"
)

def predict_audio(audio_path):

    waveform, sr = librosa.load(
        audio_path,
        sr=16000
    )

    scores, embeddings, spectrogram = yamnet_model(
        waveform
    )

    embedding = np.mean(
        embeddings.numpy(),
        axis=0
    ).reshape(1, -1)

    prediction = model.predict(
        embedding
    )

    label = encoder.inverse_transform(
        prediction
    )

    return label[0]

uploaded_file = st.file_uploader(
    "Upload WAV file",
    type=["wav"]
)

if uploaded_file:

    with open(
        "temp.wav",
        "wb"
    ) as f:
        f.write(
            uploaded_file.read()
        )

    result = predict_audio(
        "temp.wav"
    )

    st.success(
        f"Predicted Sound: {result}"
    )