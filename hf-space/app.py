import os
import tempfile

os.environ["COQUI_TOS_AGREED"] = "1"

import gradio as gr
import torch
from TTS.api import TTS

try:
    torch.set_num_threads(max(1, os.cpu_count() or 2))
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
REF_WAV = os.path.join(HERE, "voice_sample.wav")

LANGS = {
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
    "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi",
}

print("XTTS v2 model load ho raha hai (pehli baar 5-10 minute lag sakte hain)...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
print("Model ready.")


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


demo = gr.Interface(
    fn=speak,
    inputs=[
        gr.Textbox(label="Text"),
        gr.Textbox(label="Language code (hi / en)", value="hi"),
    ],
    outputs=gr.Audio(type="filepath", label="Cloned voice"),
    title="Voice Clone (XTTS v2)",
    api_name="speak",
)

if __name__ == "__main__":
    demo.queue().launch()
