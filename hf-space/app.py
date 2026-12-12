import os
import tempfile

os.environ["COQUI_TOS_AGREED"] = "1"

import gradio as gr
import numpy as np
import torch
from scipy.io import wavfile
from transformers import pipeline
from TTS.api import TTS

try:
    torch.set_num_threads(max(1, os.cpu_count() or 2))
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
REF_WAV = os.path.join(HERE, "voice_sample.wav")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "openai/whisper-small")

LANGS = {
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
    "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi",
}

print("XTTS v2 model load ho raha hai (pehli baar 5-10 minute lag sakte hain)...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
print("XTTS ready.")

print("Whisper model load ho raha hai...")
asr = pipeline(
    "automatic-speech-recognition",
    model=WHISPER_MODEL,
    device=-1,
    chunk_length_s=30,
)
print("Whisper ready.")


def speak(text, language):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Text khali hai")
    language = (language or "hi").strip().lower()
    if language not in LANGS:
        language = "en"
    out_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    tts.tts_to_file(
        text=text,
        speaker_wav=REF_WAV,
        language=language,
        file_path=out_path,
    )
    return out_path


def transcribe(audio_path, language):
    if not audio_path:
        raise gr.Error("Audio nahi mila")
    try:
        sr, data = wavfile.read(audio_path)
    except Exception:
        raise gr.Error("Sirf wav audio chalega")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    else:
        arr = data.astype(np.float32)
    kwargs = {"task": "transcribe"}
    lang = (language or "").strip().lower()
    if lang:
        kwargs["language"] = lang
    result = asr({"raw": arr, "sampling_rate": int(sr)}, generate_kwargs=kwargs)
    return (result.get("text") or "").strip()


with gr.Blocks(title="Voice Clone + Whisper") as demo:
    gr.Markdown("# Voice Clone (XTTS v2) + Speech to Text (Whisper)")
    with gr.Tab("Text to cloned voice"):
        t_text = gr.Textbox(label="Text")
        t_lang = gr.Textbox(label="Language code (hi / en)", value="hi")
        t_btn = gr.Button("Speak")
        t_out = gr.Audio(type="filepath", label="Cloned voice")
        t_btn.click(speak, [t_text, t_lang], t_out, api_name="speak")
    with gr.Tab("Audio to text"):
        s_audio = gr.Audio(type="filepath", label="WAV audio")
        s_lang = gr.Textbox(label="Language code (hi / en, khali = auto)", value="hi")
        s_btn = gr.Button("Transcribe")
        s_out = gr.Textbox(label="Text")
        s_btn.click(transcribe, [s_audio, s_lang], s_out, api_name="transcribe")

if __name__ == "__main__":
    demo.queue().launch()
