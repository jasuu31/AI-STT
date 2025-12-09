import sounddevice as sd
import numpy as np
import speech_recognition as sr
import requests
import pyttsx3

# Flask chatbot API endpoint
API_URL = "http://127.0.0.1:5000/get"

# Text-to-speech engine
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def listen():
    samplerate = 16000
    duration = 4  # seconds
    print("🎤 Listening...")

    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
    sd.wait()

    audio = (audio * 32767).astype(np.int16)

    recognizer = sr.Recognizer()
    audio_data = sr.AudioData(audio.tobytes(), samplerate, 2)

    try:
        text = recognizer.recognize_google(audio_data)
        print("You said:", text)
        return text
    except Exception:
        print("❌ Could not recognize speech.")
        return ""

def chat_with_bot(message):
    response = requests.post(API_URL, json={"msg": message}).json()
    bot_reply = response["response"]
    
    print("Bot:", bot_reply)
    speak(bot_reply)

while True:
    print("\n🎙 Say something (or say 'exit' to quit)")
    user_text = listen()

    if user_text.lower() in ["exit", "quit", "stop"]:
        print("👋 Exiting voice chatbot.")
        break

    if user_text.strip():
        chat_with_bot(user_text)
