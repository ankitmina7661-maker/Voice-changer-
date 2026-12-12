import asyncio
import logging
import os
import re
import tempfile

import httpx
import imageio_ffmpeg
from gradio_client import Client, handle_file
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO
)
log = logging.getLogger("free-voice-bot")

# ---------- Config (Railway Variables se aayega) ----------
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
SPACE_ID = os.environ.get("SPACE_ID", "").strip()  # example: ankit/voice-clone
STT_LANGUAGE = os.environ.get("STT_LANGUAGE", "hi").strip()
LATIN_LANG = os.environ.get("LATIN_LANG", "en").strip() or "en"
ALLOWED_RAW = os.environ.get("ALLOWED_USER_IDS", "").strip()
ALLOWED = {int(x) for x in ALLOWED_RAW.split(",") if x.strip().isdigit()}

MAX_CHARS = 400
SPACE_TIMEOUT = 600
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

http: httpx.AsyncClient = None  # type: ignore
_space_client = None
_bg_tasks = []


# ---------- Helpers ----------
def is_allowed(update: Update) -> bool:
    if not ALLOWED:
        return True
    user = update.effective_user
    return bool(user and user.id in ALLOWED)


def detect_lang(text: str) -> str:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    return LATIN_LANG


async def run_ffmpeg(data: bytes, out_args: list, out_ext: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "input.bin")
        out = os.path.join(d, "output." + out_ext)
        with open(inp, "wb") as f:
            f.write(data)
        proc = await asyncio.create_subprocess_exec(
            FFMPEG, "-y", "-i", inp, *out_args, out,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, err = await proc.communicate()
        if proc.returncode != 0 or not os.path.exists(out):
            raise RuntimeError("ffmpeg error: " + err.decode(errors="ignore")[-300:])
        with open(out, "rb") as f:
            return f.read()


async def to_wav16k(data: bytes) -> bytes:
    return await run_ffmpeg(
        data, ["-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"], "wav"
    )


async def to_ogg_opus(data: bytes) -> bytes:
    return await run_ffmpeg(
        data,
        ["-vn", "-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-ac", "1"],
        "ogg",
    )


def get_client() -> Client:
    global _space_client
    if _space_client is None:
        _space_client = Client(SPACE_ID, verbose=False)
    return _space_client


def reset_client():
    global _space_client
    _space_client = None


def first_item(res):
    if isinstance(res, (list, tuple)):
        res = res[0] if res else None
    return res


def call_space_tts(text: str, lang: str) -> str:
    """Blocking: Space se cloned voice (wav file path) mangwata hai."""
    try:
        job = get_client().submit(text, lang, api_name="/speak")
        res = first_item(job.result(timeout=SPACE_TIMEOUT))
    except Exception:
        reset_client()
        raise
    if isinstance(res, dict):
        res = res.get("value") or res.get("path") or res.get("name")
    if isinstance(res, dict):
        res = res.get("path") or res.get("name")
    if not res or not isinstance(res, str) or not os.path.exists(res):
        raise RuntimeError("Space se audio file nahi mili")
    return res


def call_space_stt(wav_bytes: bytes) -> str:
    """Blocking: Space ke Whisper se audio ko text banata hai."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "input.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)
        try:
            job = get_client().submit(
                handle_file(path), STT_LANGUAGE, api_name="/transcribe"
            )
            res = first_item(job.result(timeout=SPACE_TIMEOUT))
        except Exception:
            reset_client()
            raise
    return str(res or "").strip()


async def synth(text: str) -> bytes:
    lang = detect_lang(text)
    wav_path = await asyncio.to_thread(call_space_tts, text, lang)
    with open(wav_path, "rb") as f:
        return f.read()


async def send_voice(update: Update, wav_bytes: bytes):
    ogg = await to_ogg_opus(wav_bytes)
    await update.message.reply_voice(voice=ogg)


def friendly_error(e: Exception) -> str:
    return (
        "❌ आवाज़ नहीं बन पाई।\n"
        "अगर Space सो रहा था तो वह जाग रहा होगा, 3-5 मिनट बाद फिर से भेजो।\n\n"
        f"Detail: {str(e)[:300]}"
    )


async def keep_space_awake():
    slug = SPACE_ID.replace("/", "-").replace("_", "-").replace(".", "-").lower()
    url = f"https://{slug}.hf.space"
    while True:
        try:
            await http.get(url, timeout=60)
        except Exception:
            pass
        await asyncio.sleep(1800)


# ---------- Handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    await update.message.reply_text(
        "नमस्ते! 🎙️\n\n"
        "मुझे टेक्स्ट लिखकर भेजो या वॉइस/ऑडियो भेजो, "
        "मैं उसे क्लोन की हुई आवाज़ में बदलकर वॉइस मैसेज भेज दूँगा।\n\n"
        "ध्यान रखो: फ्री वर्ज़न है, इसलिए आवाज़ बनने में 1-3 मिनट लग सकते हैं।"
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    if len(text) > MAX_CHARS:
        await update.message.reply_text(
            f"टेक्स्ट बहुत लंबा है। {MAX_CHARS} अक्षर से कम भेजो।"
        )
        return
    try:
        await update.message.reply_text("⏳ आवाज़ बन रही है, थोड़ा रुको...")
        await update.message.chat.send_action(ChatAction.RECORD_VOICE)
        wav = await synth(text)
        await send_voice(update, wav)
    except Exception as e:
        log.exception("text handler error")
        await update.message.reply_text(friendly_error(e))


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    msg = update.message
    media = msg.voice or msg.audio or msg.video_note or msg.document
    if not media:
        return
    try:
        await msg.reply_text("⏳ सुन रहा हूँ और आवाज़ बना रहा हूँ, थोड़ा रुको...")
        await msg.chat.send_action(ChatAction.RECORD_VOICE)
        tg_file = await media.get_file()
        raw = bytes(await tg_file.download_as_bytearray())
        wav16 = await to_wav16k(raw)
        text = await asyncio.to_thread(call_space_stt, wav16)
        if not text:
            await msg.reply_text("आवाज़ समझ नहीं आई, दोबारा साफ़ बोलकर भेजो।")
            return
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
        wav = await synth(text)
        await send_voice(update, wav)
    except Exception as e:
        log.exception("audio handler error")
        await msg.reply_text(friendly_error(e))


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    log.error("Unhandled error", exc_info=context.error)


async def post_init(app):
    global http
    http = httpx.AsyncClient(timeout=180)
    _bg_tasks.append(asyncio.create_task(keep_space_awake()))
    log.info("Bot start ho gaya.")


async def post_shutdown(app):
    for t in _bg_tasks:
        t.cancel()
    if http:
        await http.aclose()


def main():
    if not BOT_TOKEN:
        raise SystemExit("BOT_TOKEN variable set nahi hai")
    if not SPACE_ID:
        raise SystemExit("SPACE_ID variable set nahi hai (example: username/voice-clone)")

    app = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        .read_timeout(60)
        .write_timeout(60)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO | filters.VIDEO_NOTE | filters.Document.AUDIO,
            handle_audio,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(on_error)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
