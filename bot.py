import asyncio
import logging
import tempfile
from pathlib import Path

import cv2
import numpy as np
import httpx
from PIL import Image
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

# Import Real-ESRGAN
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

from config import TELEGRAM_BOT_TOKEN

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Initialize the model ONCE when the bot starts (runs on CPU)
logger.info("⏳ Loading AI model into memory (this takes ~10 seconds)...")
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
upsampler = RealESRGANer(
    scale=4,
    model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    model=model,
    tile=128,       # CRITICAL: Processes in small chunks to prevent RAM crashes on cheap VPS
    tile_pad=10,
    pre_pad=0,
    half=False,     # Must be False for CPU
    device="cpu"    # Force CPU usage
)
logger.info("✅ AI model loaded successfully!")

async def upscale_to_4k_local(image_bytes: bytes) -> bytes:
    """Upscale image locally on the VPS CPU (100% free, no API limits)."""
    loop = asyncio.get_event_loop()
    
    def process_image():
        # 1. Decode bytes to OpenCV image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 2. Run upscaling (this is the heavy part)
        output, _ = upsampler.enhance(img, outscale=4)
        
        # 3. Encode back to PNG bytes
        _, buffer = cv2.imencode('.png', output)
        return buffer.tobytes()

    # Run in a separate thread so it doesn't freeze the Telegram bot
    return await loop.run_in_executor(None, process_image)

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🖼️ Send me any blurry or low-resolution photo and I'll upscale it to 4K for FREE!"
    )

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    status_msg = await update.message.reply_text("⏳ Upscaling to 4K on our server... (30-60 seconds)")
    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)

        buf = bytearray()
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("GET", file.file_path) as r:
                r.raise_for_status()
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)

        upscaled = await upscale_to_4k_local(bytes(buf))

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(upscaled)
            tmp_path = tmp.name

        await update.message.reply_document(
            document=Path(tmp_path),
            filename="upscaled_4k.png",
            caption="✨ 4K upscaled! (100% Free)",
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

    logger.info("🚀 Local Upscale Bot is running...")
    app.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
