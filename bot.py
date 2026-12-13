import asyncio
import json
import logging
import os
import tempfile

import httpx
import imageio_ffmpeg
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
log = logging.getLogger("gradium-voice-bot")

# ---------- Config (Railway Variables se aayega) ----------
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
API_KEY = os.environ.get("GRADIUM_API_KEY", "").strip()
VOICE_ID = os.environ.get("VOICE_ID", "").strip()
STT_LANGUAGE = os.environ.get("STT_LANGUAGE", "hi").strip()
ALLOWED_RAW = os.environ.get("ALLOWED_USER_IDS", "").strip()
ALLOWED = {int(x) for x in ALLOWED_RAW.split(",") if x.strip().isdigit()}

MAX_CHARS = 1000  # Gradium free tier: ek baar mein 1500 characters tak
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
TTS_URLS = [
    "https://api.gradium.ai/api/post/speech/tts",
    "https://api.gradium.ai/api/speech/tts",
]
STT_URL = "https://api.gradium.ai/api/post/speech/asr"

http: httpx.AsyncClient = None  # type: ignore


# ---------- Helpers ----------
def is_allowed(update: Update) -> bool:
    if not ALLOWED:
        return True
    user = update.effective_user
    return bool(user and user.id in ALLOWED)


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


async def to_wav24k(data: bytes) -> bytes:
    return await run_ffmpeg(
        data, ["-vn", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le"], "wav"
    )


async def to_ogg_opus(data: bytes) -> bytes:
    return await run_ffmpeg(
        data,
        ["-vn", "-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-ac", "1"],
        "ogg",
    )


def parse_ndjson_text(body: str) -> str:
    parts = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "text":
            t = str(msg.get("text", "")).strip()
            if t:
                parts.append(t)
        elif kind == "error":
            raise RuntimeError("Gradium STT error: " + str(msg)[:300])
    return " ".join(parts).strip()


async def gradium_tts(text: str) -> bytes:
    payload = {
        "text": text,
        "voice_id": VOICE_ID,
        "output_format": "wav",
        "only_audio": True,
    }
    last_err = "unknown"
    for url in TTS_URLS:
        r = await http.post(url, headers={"x-api-key": API_KEY}, json=payload)
        if r.status_code in (404, 405):
            last_err = f"{r.status_code} {r.text[:200]}"
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"Gradium TTS {r.status_code}: {r.text[:300]}")
        if not r.content.startswith(b"RIFF"):
            raise RuntimeError(
                "Gradium se audio nahi mila: " + r.content[:200].decode(errors="ignore")
            )
        return r.content
    raise RuntimeError("Gradium TTS endpoint nahi mila: " + last_err)


async def gradium_stt(wav_bytes: bytes) -> str:
    params = {}
    if STT_LANGUAGE:
        params["json_config"] = json.dumps({"language": STT_LANGUAGE})
    r = await http.post(
        STT_URL,
        params=params,
        content=wav_bytes,
        headers={"x-api-key": API_KEY, "Content-Type": "audio/wav"},
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Gradium STT {r.status_code}: {r.text[:300]}")
    return parse_ndjson_text(r.text)


async def send_voice(update: Update, wav_bytes: bytes):
    ogg = await to_ogg_opus(wav_bytes)
    await update.message.reply_voice(voice=ogg)


def friendly_error(e: Exception) -> str:
    return f"❌ Could not generate the voice.\n\nDetail: {str(e)[:350]}"


# ---------- Handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    await update.message.reply_text(
        "Hello! 🎙️\n\n"
        "Send me any text, voice message or audio, "
        "and I will reply with it spoken in the cloned voice."
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    if len(text) > MAX_CHARS:
        await update.message.reply_text(
            f"Text is too long. Please send less than {MAX_CHARS} characters."
        )
        return
    try:
        await update.message.chat.send_action(ChatAction.RECORD_VOICE)
        wav = await gradium_tts(text)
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
        await msg.chat.send_action(ChatAction.RECORD_VOICE)
        tg_file = await media.get_file()
        raw = bytes(await tg_file.download_as_bytearray())
        wav_in = await to_wav24k(raw)
        text = await gradium_stt(wav_in)
        if not text:
            await msg.reply_text("I could not understand the audio. Please speak clearly and send it again.")
            return
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
        wav_out = await gradium_tts(text)
        await send_voice(update, wav_out)
    except Exception as e:
        log.exception("audio handler error")
        await msg.reply_text(friendly_error(e))


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    log.error("Unhandled error", exc_info=context.error)


async def post_init(app):
    global http
    http = httpx.AsyncClient(timeout=180)
    log.info("Bot start ho gaya.")


async def post_shutdown(app):
    if http:
        await http.aclose()


def main():
    if not BOT_TOKEN:
        raise SystemExit("BOT_TOKEN variable set nahi hai")
    if not API_KEY:
        raise SystemExit("GRADIUM_API_KEY variable set nahi hai")
    if not VOICE_ID:
        raise SystemExit("VOICE_ID variable set nahi hai")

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
