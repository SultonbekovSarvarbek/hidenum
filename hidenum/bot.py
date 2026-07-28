"""Telegram bot: send a car photo, get it back with the plate blurred."""

from __future__ import annotations

import asyncio
import logging
import os
import time

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from hidenum.plate_blur import hide_plates

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s - %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("hidenum")

MAX_PHOTO_BYTES = 20 * 1024 * 1024

GREETING = (
    "Привет! Пришли фото машины — верну его с замазанным номером.\n\n"
    "Можно отправлять как фото или как файл. Несколько машин в кадре — "
    "закрою все номера, которые найду."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(GREETING)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message

    if message.photo:
        file_id = message.photo[-1].file_id  # last entry is the largest size
    elif message.document:
        if message.document.file_size and message.document.file_size > MAX_PHOTO_BYTES:
            await message.reply_text("Файл слишком большой, пришли до 20 МБ.")
            return
        file_id = message.document.file_id
    else:
        return

    await message.chat.send_action(ChatAction.UPLOAD_PHOTO)

    try:
        photo_file = await context.bot.get_file(file_id)
        data = bytes(await photo_file.download_as_bytearray())
    except Exception:
        log.exception("failed to download photo")
        await message.reply_text("Не смог скачать фото, попробуй ещё раз.")
        return

    try:
        # Inference is CPU-bound and blocking - keep the event loop free so the
        # bot stays responsive to other chats.
        started = time.monotonic()
        result = await asyncio.to_thread(hide_plates, data)
        log.info(
            "chat=%s size=%dKB plates=%d in %.1fs",
            message.chat_id,
            len(data) // 1024,
            result.plates_found,
            time.monotonic() - started,
        )
    except Exception:
        log.exception("failed to process photo")
        await message.reply_text("Не смог обработать фото. Пришли другое.")
        return

    if result.plates_found == 0:
        await message.reply_text(
            "Номер на фото не нашёл. Попробуй кадр, где табличка видна крупнее."
        )
        return

    caption = (
        "Готово, номер замазан."
        if result.plates_found == 1
        else f"Готово, замазал номеров: {result.plates_found}."
    )
    await message.reply_photo(photo=result.image, caption=caption)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set (see .env.example)")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(
        MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo)
    )

    log.info("bot started")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
