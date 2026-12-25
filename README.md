# TRCSHI Lab · GameGuide

[Репозиторій проєкту](https://github.com/NureBalytskyiIhor/rag-project-balytskyi)

Локальний RAG-довідник з механік і проходження відеоігор. Гравець ставить запитання англійською й отримує коротку підказку з посиланнями на дописи Arqade. Якщо доказів бракує, система має повідомити про це.

## Стан ЛР1
Спроєктовано систему. Діаграма та рішення містяться у [звіті](reports/lab-1/report.pdf). Програму й індекс заплановано на ЛР2–4. Нижче наведено підготовку середовища для цих етапів.

## Встановлення у Windows PowerShell
Встановити [Python 3.11 x64](https://www.python.org/downloads/) з Python Launcher та [Ollama](https://ollama.com/download/windows). Запустити Ollama. З кореня проєкту виконати

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
# Лише якщо моделі немає у списку
ollama pull qwen2.5:3b
~~~

Перевірка залежностей і завантаження моделі пошуку за наявності інтернету

~~~powershell
.\.venv\Scripts\python.exe -c "import chromadb, rank_bm25, ollama; from sentence_transformers import SentenceTransformer; print(SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').encode('game').shape)"
ollama run qwen2.5:3b "Reply with OK"
~~~

## Дані та етапи
- ЛР2 — отримати через [Stack Exchange API](https://api.stackexchange.com/docs) до 1 000 пар із сайту gaming. Обидва тексти мають бути під CC BY-SA 4.0. Зберегти авторів, URL, версії ліцензій і відомості про зміни. Очищені похідні тексти поширювати на тих самих умовах.
- ЛР3 — індекс Chroma, тестові запити й вимірювання Recall.
- ЛР4 — об’єднання пошуку BM25 і векторного пошуку через RRF, генерація та перевірка посилань.
- ЛР5 — оцінювання відповідей, посилань і відмов.

Каталог src/ призначено для модулів програми, config/ для параметрів, reports/ для звітів. Заплановані параметри можна переглянути у config/design.json.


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
