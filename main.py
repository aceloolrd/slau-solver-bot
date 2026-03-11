import ast
import asyncio
import logging
import sys

import numpy as np
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import KeyboardButton, ReplyKeyboardMarkup
from decouple import config

from solvers import cramer, gaussian, iterative, seidel

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

TOKEN = config("BOT_TOKEN")

bot = Bot(token=TOKEN)
dp = Dispatcher()

METHODS = {
    "Метод Крамера": cramer,
    "Метод Гаусса": gaussian,
    "Метод итерации": iterative,
    "Метод Зейделя": seidel,
}

# Per-user FSM state: {user_id: {state, method, A}}
user_states: dict[int, dict] = {}

KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=m)] for m in METHODS],
    resize_keyboard=True,
)

MATRIX_EXAMPLE = "[[4, 2, -1], [5, 3, -2], [3, 2, -3]]"
VECTOR_EXAMPLE = "[1, 2, 0]"


@dp.message(Command("start"))
async def cmd_start(message: types.Message) -> None:
    user_states[message.from_user.id] = {"state": None, "method": None, "A": None}
    await message.answer(
        "Привет! Я решаю системы линейных уравнений (СЛАУ).\n"
        "Выберите численный метод:",
        reply_markup=KEYBOARD,
    )


@dp.message(lambda m: m.text in METHODS)
async def choose_method(message: types.Message) -> None:
    uid = message.from_user.id
    user_states[uid] = {"state": "awaiting_A", "method": message.text, "A": None}
    await message.answer(
        f"Метод: <b>{message.text}</b>\n\n"
        "Введите матрицу коэффициентов <b>A</b> в виде списка строк:\n"
        f"<code>{MATRIX_EXAMPLE}</code>",
        parse_mode="HTML",
    )


@dp.message()
async def input_handler(message: types.Message) -> None:
    uid = message.from_user.id
    state = user_states.get(uid, {}).get("state")

    if state == "awaiting_A":
        try:
            raw = ast.literal_eval(message.text)
            A = np.array(raw, dtype=float)
            if A.ndim != 2 or A.shape[0] != A.shape[1]:
                await message.answer("Матрица должна быть квадратной. Попробуйте ещё раз.")
                return
            user_states[uid]["A"] = A
            user_states[uid]["state"] = "awaiting_b"
            await message.answer(
                f"Матрица принята ({A.shape[0]}×{A.shape[1]}).\n\n"
                "Введите вектор свободных членов <b>b</b>:\n"
                f"<code>{VECTOR_EXAMPLE}</code>",
                parse_mode="HTML",
            )
        except Exception:
            await message.answer(
                "Не удалось разобрать матрицу. Проверьте формат:\n"
                f"<code>{MATRIX_EXAMPLE}</code>",
                parse_mode="HTML",
            )

    elif state == "awaiting_b":
        try:
            raw = ast.literal_eval(message.text)
            b = np.array(raw, dtype=float)
            A = user_states[uid]["A"]
            if b.ndim != 1 or b.shape[0] != A.shape[0]:
                await message.answer(
                    f"Вектор b должен содержать {A.shape[0]} элементов."
                )
                return

            method_name = user_states[uid]["method"]
            solver = METHODS[method_name]
            result = solver(A, b)

            if isinstance(result, str):
                await message.answer(f"Ошибка: {result}")
            else:
                lines = "\n".join(f"x{i+1} = {v:.6g}" for i, v in enumerate(result))
                await message.answer(
                    f"Метод: <b>{method_name}</b>\n\nРешение:\n<code>{lines}</code>",
                    parse_mode="HTML",
                )

            user_states[uid] = {"state": None, "method": None, "A": None}
        except Exception:
            await message.answer(
                "Не удалось разобрать вектор. Проверьте формат:\n"
                f"<code>{VECTOR_EXAMPLE}</code>",
                parse_mode="HTML",
            )

    else:
        await message.answer(
            "Выберите метод на клавиатуре или введите /start.",
            reply_markup=KEYBOARD,
        )


async def main() -> None:
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
