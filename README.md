# TRCSHI Lab · GameGuide

GameGuide знаходить підказки з відеоігор в англомовних дописах Arqade. На етапі ЛР3 програма повертає п’ять найближчих уривків з ідентифікаторами й оцінками подібності. Генерацію відповідей заплановано на ЛР4.

## Етапи проєкту

| Робота | Результат | Матеріали |
|---|---|---|
| ЛР1 | Сценарій використання й архітектура | [Звіт](reports/lab-1/report.pdf) |
| ЛР2 | 1 000 документів і 1 862 уривки | [Звіт](reports/lab-2/report.pdf) · [Картка даних](reports/lab-2/data-card.md) |
| ЛР3 | Векторний індекс, пошук і оцінювання | [Звіт Markdown](reports/lab-3/report.md) · [PDF](reports/lab-3/report.pdf) · [Відеозапис](https://youtu.be/mgp4U4hHWP8) |

Наступні етапи — гібридний пошук BM25 і RRF, генерація через Ollama (ЛР4) та перевірка відповідей, цитат і відмов (ЛР5). Параметри проєкту наведено у [config/design.json](config/design.json).

## ЛР3. Запуск у Windows PowerShell

Виконуйте команди з кореня репозиторію, де розташовані папки src і data. Для ЛР3 достатньо CPU. Встановлювати застосунок Ollama або завантажувати Qwen на цьому етапі не потрібно.

### 1. Підготовка середовища

Перевірено на Python 3.13.1. Для нового локального середовища виконайте

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "chromadb==1.3.5" "sentence-transformers==5.1.2" "transformers==4.57.3" "torch==2.9.1"
~~~

### 2. Побудова й перевірка індексу

У репозиторії вже є data/documents.jsonl та data/chunks.jsonl. Повторно завантажувати корпус не потрібно. Перший запуск потребує інтернету для отримання моделі all-MiniLM-L6-v2. Індекс створюється локально в index/chroma.

~~~powershell
.\.venv\Scripts\python.exe src/build_index.py
.\.venv\Scripts\python.exe src/build_index.py --check
~~~

Перша команда перебудовує колекцію gameguide. Для перевірки наявного індексу достатньо другої. Очікуваний результат — 1 862 вектори розмірності 384 та повідомлення PASS.

### 3. Семантичний пошук

~~~powershell
.\.venv\Scripts\python.exe src/search.py "How do I put my gun away in Cyberpunk 2077?"
~~~

Для повного тексту п’яти уривків і посилань на відповіді додайте параметр --full.

### 4. Оцінювання

~~~powershell
.\.venv\Scripts\python.exe src/evaluate.py
~~~

Скрипт порівнює основний індекс, чотири значення ef_search на тестовому графі та точний косинусний пошук. Кожен запуск оновлює [metrics.json](reports/lab-3/metrics.json).

На [22 тестових запитах](tests/eval-set.jsonl) Recall@5 і Recall@10 становили 100 %. Для 21 запиту еталонний уривок був першим, для одного — п’ятим. Ці показники стосуються лише цієї вибірки.

## ЛР2. Корпус Arqade

Для цього етапу достатньо Python, requests і beautifulsoup4. Виконувати з кореня TRCSHI-Lab.

~~~powershell
python -m pip install requests beautifulsoup4
python src/download.py
python src/prepare.py
python src/check.py
~~~

Перша команда зі скриптом кешує відповіді API у data/raw/. Наступні запуски використовують кеш. Повторне отримання даних без кешу може змінити склад вибірки. Для перевірки вже опублікованого корпусу достатньо python src/check.py без завантаження. Випадкова вибірка для перегляду зберігається в data/raw/sample.jsonl.

[Картка даних та умови CC BY-SA 4.0](reports/lab-2/data-card.md). Авторство уривків визначається через doc_id у data/documents.jsonl.

