# SLAU Solver Bot

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![aiogram](https://img.shields.io/badge/aiogram-3.7-green)](https://github.com/aiogram/aiogram)
[![pytest](https://img.shields.io/badge/tested%20with-pytest-orange)](test_solvers.py)

A Telegram bot for solving systems of linear equations (SLAE) using four numerical methods implemented from scratch with NumPy.

---

## Features

- **4 solvers** — each selectable via inline keyboard:
  - **Cramer's rule** — determinant-based, own recursive implementation
  - **Gaussian elimination** — with partial pivoting
  - **Simple iteration (Jacobi-style)** — converges for diagonally dominant systems
  - **Gauss–Seidel method** — faster convergence for symmetric positive-definite systems
- Input arbitrary *n×n* systems as Python-style lists
- Graceful error messages for singular / non-convergent systems
- All credentials via `.env` — no hardcoded secrets
- **16 unit tests** covering correctness, edge cases, and cross-method consistency

## Project Structure

```
slau-solver-bot/
├── main.py          # Telegram bot — handlers, FSM, keyboard
├── solvers.py       # Pure math — 4 numerical methods
├── test_solvers.py  # pytest test suite (16 tests)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/aceloolrd/slau-solver-bot.git
cd slau-solver-bot
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Set BOT_TOKEN in .env (get it from @BotFather)
```

### 3. Run

```bash
python main.py
```

### 4. Run tests (no bot token needed)

```bash
pytest test_solvers.py -v
```

## Usage

1. Send `/start`
2. Choose a method from the keyboard
3. Enter matrix **A** as a nested list:
   ```
   [[4, 2, -1], [5, 3, -2], [3, 2, -3]]
   ```
4. Enter vector **b**:
   ```
   [1, 2, 0]
   ```
5. Receive the solution `x₁, x₂, x₃`

## Methods — When to Use

| Method | Best for | Limitation |
|---|---|---|
| Cramer | Small systems (≤4×4) | Fails if det(A) = 0 |
| Gaussian | General use | — |
| Iteration | Diagonally dominant systems | May not converge |
| Seidel | Symmetric positive-definite | May not converge |

## Tech Stack

| Layer | Technology |
|---|---|
| Telegram | aiogram 3.7 |
| Numerics | NumPy 1.26 |
| Config | python-decouple |
| Tests | pytest |

---

---

# SLAU Solver Bot — RU

Telegram-бот для решения систем линейных алгебраических уравнений (СЛАУ) четырьмя численными методами, реализованными на NumPy с нуля.

## Возможности

- **4 решателя** на выбор через клавиатуру:
  - **Метод Крамера** — через определители (рекурсивная реализация без `np.linalg.det`)
  - **Метод Гаусса** — с частичным выбором главного элемента
  - **Метод простой итерации** (схема Якоби) — для диагонально-доминантных систем
  - **Метод Зейделя** — ускоренная сходимость для симметричных положительно-определённых матриц
- Ввод произвольной системы *n×n* в виде Python-списков
- Информативные сообщения об ошибках (вырожденная матрица, отсутствие сходимости)
- Все токены через `.env` — никаких секретов в коде
- **16 unit-тестов** на корректность, граничные случаи и согласованность методов

## Быстрый старт

```bash
git clone https://github.com/aceloolrd/slau-solver-bot.git
cd slau-solver-bot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # вставь BOT_TOKEN
python main.py
```

## Запуск тестов

```bash
pytest test_solvers.py -v
```

Тесты проверяют математику независимо от бота — токен не нужен.

## Как пользоваться

1. `/start` → выбери метод
2. Введи матрицу A: `[[4, 2, -1], [5, 3, -2], [3, 2, -3]]`
3. Введи вектор b: `[1, 2, 0]`
4. Получи ответ: `x1, x2, x3`
