import asyncio, logging, os, tempfile
from pathlib import Path
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from dotenv import load_dotenv
from storage import Store
from face_engine import FaceEngine

load_dotenv()
TOKEN = os.getenv("BOT_TOKEN", "").strip()
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "").split(",") if x.strip().isdigit()}
DB_PATH = os.getenv("DB_PATH", "/app/data/faces.db")
PHOTO_DIR = Path(os.getenv("PHOTO_DIR", "/app/data/photos"))
MATCH_LIMIT = int(os.getenv("MATCH_LIMIT", "5"))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.637"))
SEARCH_AUTHORIZED = set()
if not TOKEN:
    raise RuntimeError("Set BOT_TOKEN in the hosting environment.")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("facesearch")
store, engine, dp = Store(DB_PATH, PHOTO_DIR), FaceEngine(), Dispatcher()

CONSENT = ("FaceSearch — добровольный каталог участников.\n\nНажимая «Согласен», вы подтверждаете, что отправляете собственное фото, "
"разрешаете обработать его для создания биометрического шаблона и сделать доступным для сравнения с фото других согласившихся участников. "
"Не загружайте чужие фотографии. Сходство не доказывает личность.\n\nОтозвать согласие и удалить данные можно командой /delete.")
def kb_consent():
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Согласен и продолжить", callback_data="consent_yes"), InlineKeyboardButton(text="Не согласен", callback_data="consent_no")]])
def kb_menu():
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Добавить / обновить моё фото", callback_data="upload")],[InlineKeyboardButton(text="Как работает поиск", callback_data="help_search")],[InlineKeyboardButton(text="Удалить мои данные", callback_data="delete_confirm")]])

@dp.message(CommandStart())
async def start(m: Message): await m.answer(CONSENT, reply_markup=kb_consent())

@dp.callback_query(F.data == "consent_yes")
async def consent_yes(c: CallbackQuery):
    u=c.from_user; store.set_consent(u.id,u.username or "",u.full_name or "")
    await c.message.answer("Согласие сохранено. Отправь собственное фото как обычное фото Telegram.",reply_markup=kb_menu()); await c.answer()

@dp.callback_query(F.data == "consent_no")
async def consent_no(c: CallbackQuery):
    await c.message.answer("Согласие не дано. Фото и биометрические шаблоны не сохраняются."); await c.answer()

@dp.callback_query(F.data == "upload")
async def upload(c: CallbackQuery):
    await c.message.answer("Отправь своё фото как фотографию, не как файл." if store.has_consent(c.from_user.id) else "Сначала запусти /start и дай согласие."); await c.answer()

@dp.callback_query(F.data == "help_search")
async def help_search(c: CallbackQuery):
    await c.message.answer("Поиск работает только внутри каталога людей, которые сами зарегистрировали своё фото и дали согласие. Не используй фото посторонних без разрешения. Оценка сходства — техническая метрика, а не подтверждение личности."); await c.answer()

@dp.callback_query(F.data == "delete_confirm")
async def delete_confirm(c: CallbackQuery):
    await c.message.answer("Для удаления фото и биометрического шаблона отправь /delete."); await c.answer()

@dp.message(Command("help"))
async def help_cmd(m: Message):
    await m.answer("/start — согласие и регистрация\n/search — сравнение среди согласившихся участников\n/delete — удалить мои данные\n/count — число участников (администратор)")

@dp.message(Command("search"))
async def search_cmd(m: Message):
    uid=m.from_user.id
    if not store.has_consent(uid): await m.answer("Сначала запусти /start и дай согласие."); return
    if not store.has_photo(uid): await m.answer("Сначала добавь своё фото в каталог."); return
    kb=InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Подтверждаю согласие изображённого человека",callback_data="search_authorize")]])
    await m.answer("Подтверди, что человек на фото дал согласие на обработку и сравнение лица. Не отправляй чужие фото без разрешения.",reply_markup=kb)

@dp.callback_query(F.data == "search_authorize")
async def authorize(c: CallbackQuery):
    uid=c.from_user.id
    if store.has_consent(uid) and store.has_photo(uid):
        SEARCH_AUTHORIZED.add(uid); await c.message.answer("Подтверждение принято. Теперь отправь фото для сравнения.")
    else: await c.message.answer("Сначала зарегистрируй своё фото через /start.")
    await c.answer()

@dp.message(Command("delete"))
async def delete_cmd(m: Message):
    SEARCH_AUTHORIZED.discard(m.from_user.id); store.delete_user(m.from_user.id)
    await m.answer("Твоё фото и биометрический шаблон удалены из каталога.")

@dp.message(Command("count"))
async def count_cmd(m: Message):
    if m.from_user.id not in ADMIN_IDS: await m.answer("Команда доступна только администратору."); return
    await m.answer(f"Участников с активным согласием: {store.count()}")

@dp.message(F.photo)
async def receive_photo(m: Message, bot: Bot):
    uid=m.from_user.id
    if not store.has_consent(uid): await m.answer("Сначала запусти /start и явно дай согласие."); return
    with tempfile.NamedTemporaryFile(suffix=".jpg",delete=False) as tmp: path=tmp.name
    try:
        f=await bot.get_file(m.photo[-1].file_id); await bot.download_file(f.file_path,destination=path)
        embedding=await asyncio.to_thread(engine.embed,path)
        if embedding is None: await m.answer("Не удалось обнаружить ровно одно лицо. Пришли другое фото."); return
        if not store.has_photo(uid):
            store.add_person(uid,embedding,path); path=None
            await m.answer("Твоё фото добавлено в добровольный каталог. Удалить его можно командой /delete."); return
        if uid not in SEARCH_AUTHORIZED: await m.answer("Чтобы начать сравнение, сначала отправь /search."); return
        SEARCH_AUTHORIZED.discard(uid)
        matches=store.search(embedding,exclude_user_id=uid,limit=MATCH_LIMIT,threshold=MATCH_THRESHOLD)
        if not matches: await m.answer("Совпадений в каталоге не найдено. Оценка сходства не подтверждает личность."); return
        lines=["Ближайшие совпадения среди участников добровольного каталога:"]
        for i,(person,score) in enumerate(matches,1):
            name=person["display_name"] or "Участник каталога"; username=f" (@{person['username']})" if person["username"] else ""
            lines.append(f"{i}. {name}{username} — расстояние: {score:.3f}")
        lines.append("Результат автоматический и не является установлением личности.")
        await m.answer("\n".join(lines))
    except Exception:
        log.exception("Photo processing failed"); await m.answer("Не удалось обработать фото. Попробуй другое изображение.")
    finally:
        if path and os.path.exists(path): os.remove(path)

@dp.message(F.document)
async def reject_document(m: Message): await m.answer("Отправь изображение как фотографию Telegram, не как файл.")

async def main():
    PHOTO_DIR.mkdir(parents=True,exist_ok=True); bot=Bot(TOKEN)
    try: await dp.start_polling(bot)
    finally: await bot.session.close()
if __name__ == "__main__": asyncio.run(main())
