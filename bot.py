import asyncio
import logging
import tempfile
from pathlib import Path

import httpx
import replicate
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import REPLICATE_API_TOKEN, TELEGRAM_BOT_TOKEN

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


async def upscale_to_4k(image_bytes: bytes) -> bytes:
    """Upscale an image using Real-ESRGAN via Replicate."""
    async with httpx.AsyncClient(timeout=60) as client:
        upload = await client.post(
            "https://tmpfiles.org/api/v1/upload",
            files={"file": ("input.png", image_bytes, "image/png")},
        )
        upload.raise_for_status()
        page_url = upload.json()["data"]["url"]
        direct_url = page_url.replace("tmpfiles.org/", "tmpfiles.org/dl/")

    output = await asyncio.to_thread(
        replicate.run,
        "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b",
        input={
            "image": direct_url,
            "scale": 4,
            "face_enhance": False,
        },
    )

    if isinstance(output, list):
        output = output[0]

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.get(str(output))
        r.raise_for_status()
        return r.content


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🖼️ Send me any blurry or low-resolution photo and I'll upscale it to 4K!"
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    status_msg = await update.message.reply_text(
        "⏳ Upscaling to 4K... (30-90 seconds)"
    )

    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)

        buf = bytearray()
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("GET", file.file_path) as r:
                r.raise_for_status()
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)

        upscaled = await upscale_to_4k(bytes(buf))

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(upscaled)
            tmp_path = tmp.name

        await update.message.reply_document(
            document=Path(tmp_path),
            filename="upscaled_4k.png",
            caption="✨ 4K upscaled!",
        )
        Path(tmp_path).unlink(missing_ok=True)
        await status_msg.delete()

    except Exception as e:
        logger.exception("Upscale error")
        await status_msg.edit_text(f"❌ Failed: {e}")


async def handle_other(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("📸 Send me a photo to upscale!")


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_other))

    logger.info("🚀 Upscale bot is running...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
