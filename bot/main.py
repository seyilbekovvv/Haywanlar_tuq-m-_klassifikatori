import asyncio
import io
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

BOT_TOKEN = os.getenv("BOT_TOKEN", "8865801482:AAEAi-lcMvcSRz1fDB0EyK69qV4dshByIqQ")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pet_breed_model.pth")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Zaxira ro'yxati (agar checkpoint ichida "classes" bo'lmasa ishlatiladi)
CLASS_NAMES = [
    "Abyssinian", "American Bulldog", "American Pit Bull Terrier", "Basset Hound",
    "Beagle", "Bengal", "Birman", "Bombay", "Boxer", "British Shorthair",
    "Chihuahua", "Egyptian Mau", "English Cocker Spaniel", "English Setter",
    "German Shorthaired", "Great Pyrenees", "Havanese", "Japanese Chin",
    "Keeshond", "Leonberger", "Maine Coon", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Ragdoll", "Russian Blue", "Saint Bernard",
    "Samoyed", "Scottish Terrier", "Shiba Inu", "Siamese", "Sphynx",
    "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier",
    "Bengal_extra_placeholder",
][:37]

try:
    _ds = datasets.OxfordIIITPet(
        root=DATA_DIR, split="trainval", target_types="category", download=False
    )
    CLASS_NAMES = list(_ds.classes)
except Exception:
    pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(MODEL_PATH, map_location=device)
if isinstance(checkpoint, dict) and "model_state" in checkpoint:
    if checkpoint.get("classes"):
        CLASS_NAMES = list(checkpoint["classes"])
    state_dict = checkpoint["model_state"]
else:
    state_dict = checkpoint

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(state_dict)
model.to(device)
model.eval()

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Salom! Menga mushuk yoki it rasmini yuboring — men uning zotini aniqlab beraman."
    )


@dp.message(F.photo)
async def handle_photo(message: Message, bot: Bot) -> None:
    status_msg = await message.answer("Rasm tahlil qilinyapti...")

    photo = message.photo[-1]
    file_io = io.BytesIO()
    await bot.download(photo, destination=file_io)
    file_io.seek(0)

    image = Image.open(file_io).convert("RGB")
    tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        k = min(3, len(CLASS_NAMES))
        top_probs, top_indices = torch.topk(probs, k=k)

    lines = ["<b>Aniqlangan zotlar (Top-3):</b>"]
    for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), start=1):
        breed = CLASS_NAMES[idx.item()]
        percent = prob.item() * 100
        lines.append(f"{rank}. <b>{breed}</b> — {percent:.1f}%")

    await status_msg.edit_text("\n".join(lines), parse_mode="HTML")


async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())