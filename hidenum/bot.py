"""Telegram bot: send a car photo, get it back with the plate blurred."""

from __future__ import annotations

import asyncio
import datetime as dt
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

from hidenum import stats
from hidenum.plate_blur import hide_plates

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s - %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("hidenum")

MAX_PHOTO_BYTES = 20 * 1024 * 1024


def _admin_ids() -> set[int]:
    """Parse ADMIN_IDS="123,456"; a typo there must not take the bot down."""
    ids = set()
    for part in os.getenv("ADMIN_IDS", "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError:
            log.warning("ADMIN_IDS: ignoring %r, not a number", part)
    return ids


ADMIN_IDS = _admin_ids()

GREETING = (
    "Привет! Пришли фото машины — верну его с замазанным номером.\n\n"
    "Можно отправлять как фото или как файл. Несколько машин в кадре — "
    "закрою все номера, которые найду."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if user:
        await asyncio.to_thread(stats.touch_user, user.id, user.username)
    await update.message.reply_text(GREETING)


def _fmt_ms(ms: float | None) -> str:
    return "—" if ms is None else f"{ms / 1000:.1f} с"


def _fmt_stats(s: stats.Snapshot) -> str:
    if s.since:
        started = dt.datetime.fromtimestamp(s.since, dt.timezone.utc)
        since = f"с {started:%d.%m.%Y}"
    else:
        since = "данных пока нет"

    lines = [
        f"📊 Статистика ({since})",
        "",
        "👥 Пользователи",
        f"  всего: {s.users_total}",
        f"  новых: {s.users_new_24h} за сутки / {s.users_new_7d} за 7 дней",
        f"  активных: {s.users_active_24h} за сутки / {s.users_active_7d} за 7 дней",
        "",
        "🖼 Фото",
        f"  всего: {s.photos_total}",
        f"  за сутки: {s.photos_24h} / за 7 дней: {s.photos_7d}",
        f"  номеров замазано: {s.plates_total}",
        "",
        "✅ Результаты",
        f"  успешно: {s.ok_total}",
        f"  без номера: {s.no_plates_total}",
        f"  ошибок: {s.errors_total}",
        "",
        "⏱ Обработка",
        f"  среднее: {_fmt_ms(s.avg_ms)} / p90: {_fmt_ms(s.p90_ms)}",
    ]

    if s.top_users:
        lines += ["", "🏆 Топ по числу фото"]
        for i, u in enumerate(s.top_users, 1):
            name = f"@{u.username}" if u.username else f"id {u.user_id}"
            lines.append(f"  {i}. {name} — {u.photos}")

    return "\n".join(lines)


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user

    if user and not ADMIN_IDS:
        # Nobody is configured yet, so silence would look like a broken bot.
        # Telling a user their own id gives nothing away and is what they need
        # to fill ADMIN_IDS in.
        log.warning("/stats requested but ADMIN_IDS is empty")
        await update.message.reply_text(
            f"Статистика пока никому не открыта.\nТвой Telegram id: {user.id}\n"
            "Пропиши его в переменную ADMIN_IDS и перезапусти бота."
        )
        return

    if not user or user.id not in ADMIN_IDS:
        # Stay quiet for everyone else - no reason to advertise the command.
        log.info("ignored /stats from user=%s", user.id if user else "?")
        return

    try:
        snap = await asyncio.to_thread(stats.snapshot)
    except Exception:
        log.exception("failed to build stats")
        await update.message.reply_text("Не смог собрать статистику.")
        return

    await update.message.reply_text(_fmt_stats(snap))


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    user = update.effective_user

    async def track(status: str, plates: int = 0, ms: int | None = None) -> None:
        if not user:
            return
        try:
            await asyncio.to_thread(
                stats.record,
                user.id,
                user.username,
                status,
                plates,
                ms,
                len(data) // 1024 if data else None,
            )
        except Exception:
            # Stats are never worth failing a user request over.
            log.exception("failed to record stats")

    data: bytes | None = None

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
        await track("error")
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
        await track("error", ms=int((time.monotonic() - started) * 1000))
        await message.reply_text("Не смог обработать фото. Пришли другое.")
        return

    elapsed_ms = int((time.monotonic() - started) * 1000)

    if result.plates_found == 0:
        await track("no_plates", ms=elapsed_ms)
        await message.reply_text(
            "Номер на фото не нашёл. Попробуй кадр, где табличка видна крупнее."
        )
        return

    await track("ok", plates=result.plates_found, ms=elapsed_ms)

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
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(
        MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo)
    )

    if not ADMIN_IDS:
        log.warning("ADMIN_IDS is empty - /stats is available to nobody")

    log.info("bot started, db=%s", stats.DB_PATH)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
