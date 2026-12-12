"""ЛР №4. Голосовая диспетчерская — вариант 04 «Бронирование гостиниц».

Полный конвейер: аудит датасета -> локальное распознавание Vosk ->
TF-IDF + LogisticRegression -> парная оценка ручного и ASR-текста.
"""

# Васильев Андрей
# Импорты, глобальные константы и I/O (чтение/запись CSV).


from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
import re
import sys
import unicodedata
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover - Python 3.11 имеет importlib.metadata
    PackageNotFoundError = Exception  # type: ignore[assignment]
    version = None  # type: ignore[assignment]

VARIANT_NAME = "Вариант 04 — Бронирование гостиниц"
CLASS_ORDER = ["new", "change", "cancel", "arrival"]
CLASS_NAMES = {
    "new": "Новое бронирование",
    "change": "Изменение бронирования",
    "cancel": "Отмена бронирования",
    "arrival": "Заезд и выезд",
}
DATASET_FIELDS = [
    "clip_id", "wav_path", "speaker_id", "card_id", "category", "split",
    "transcript_manual",
]
PREDICTION_FIELDS = [
    "clip_id", "category", "transcript_manual", "transcript_asr",
    "pred_manual", "pred_asr",
]
RUSSIAN_STOPWORDS = {
    "а", "без", "бы", "был", "была", "были", "быть", "в", "вам", "вас",
    "весь", "во", "вот", "все", "всего", "всех", "вы", "где", "да", "для",
    "до", "его", "ее", "ей", "ему", "если", "есть", "еще", "же", "за", "и",
    "из", "или", "им", "их", "к", "как", "ко", "когда", "кто", "ли", "мне",
    "мы", "на", "над", "надо", "наш", "не", "него", "нее", "нее", "нет", "ни",
    "них", "но", "ну", "о", "об", "один", "она", "они", "оно", "от", "по",
    "под", "при", "про", "раз", "с", "со", "так", "также", "там", "те", "тем",
    "то", "того", "тоже", "той", "только", "том", "ты", "у", "уже", "хотя", "чего",
    "чем", "что", "чтобы", "эта", "эти", "это", "я", "могу", "можно", "нужно",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    """Читает CSV в UTF-8/Windows-1251 и сохраняет запятые в последнем текстовом поле."""
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Некоторые русскоязычные CSV экспортируются из Windows в CP1251/ANSI.
        content = raw.decode("cp1251")

    reader = csv.reader(StringIO(content), strict=False)
    try:
        headers = next(reader)
    except StopIteration:
        raise ValueError(f"CSV пустой: {path.name}")

    headers = [str(name).strip().lstrip("\\ufeff") for name in headers]
    if not headers:
        raise ValueError(f"В CSV нет строки заголовков: {path.name}")

    rows: list[dict[str, str]] = []
    for line_number, values in enumerate(reader, start=2):
        if not values or not any(str(value).strip() for value in values):
            continue

        # Если запятые в последнем текстовом поле не были заключены в кавычки,
        # объединяем получившиеся фрагменты обратно в transcript_manual/scenario.
        if len(values) > len(headers):
            values = values[:len(headers) - 1] + [",".join(values[len(headers) - 1:])]
        elif len(values) < len(headers):
            values.extend([""] * (len(headers) - len(values)))

        rows.append({
            headers[index]: (value or "").strip()
            for index, value in enumerate(values)
        })

    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Записывает CSV в принятом в задании формате UTF-8 с BOM."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

# Ветин Константин
# Обработка текста, валидация WAV и аудит датасета.


def normalize_text(text: str) -> str:
    """Нижний регистр, пунктуация заменяется пробелами, пробелы схлопываются."""
    text = (text or "").lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def check_wav(path: Path) -> list[str]:
    """Проверяет, что WAV — PCM, mono, 16 bit, 16 kHz и не пустой."""
    errors: list[str] = []
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1:
                errors.append(f"каналов: {wav.getnchannels()}, требуется 1")
            if wav.getsampwidth() != 2:
                errors.append(f"размер сэмпла: {wav.getsampwidth()} байт, требуется 2")
            if wav.getframerate() != 16000:
                errors.append(f"частота: {wav.getframerate()} Гц, требуется 16000 Гц")
            if wav.getcomptype() != "NONE":
                errors.append(f"тип сжатия: {wav.getcomptype()}, требуется PCM без сжатия")
            if wav.getnframes() <= 0:
                errors.append("WAV не содержит аудиокадров")
    except (wave.Error, EOFError, OSError) as exc:
        errors.append(f"не удалось прочитать WAV ({exc})")
    return errors


def validate_project(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    """Проводит аудит dataset.csv относительно plan.csv и cards.csv."""
    errors: list[str] = []
    try:
        dataset = read_csv(root / "dataset.csv")
        plan = read_csv(root / "plan.csv")
        cards = read_csv(root / "cards.csv")
    except (OSError, ValueError) as exc:
        return [], [], [str(exc)]

    if not dataset:
        errors.append("dataset.csv пустой")
    if len(dataset) != 32:
        errors.append(f"В dataset.csv {len(dataset)} строк, по плану должно быть 32")
    if len(plan) != 32:
        errors.append(f"В plan.csv {len(plan)} строк, ожидалось 32")

    required = set(DATASET_FIELDS)
    for filename, rows in (("dataset.csv", dataset), ("plan.csv", plan)):
        if rows:
            missing = required - set(rows[0].keys())
            if missing:
                errors.append(f"{filename}: отсутствуют столбцы {', '.join(sorted(missing))}")

    plan_by_clip: dict[str, dict[str, str]] = {}
    for idx, row in enumerate(plan, start=2):
        clip_id = row.get("clip_id", "")
        if not clip_id:
            errors.append(f"plan.csv, строка {idx}: пустой clip_id")
        elif clip_id in plan_by_clip:
            errors.append(f"plan.csv, строка {idx}: повторяется clip_id {clip_id}")
        else:
            plan_by_clip[clip_id] = row

    card_by_id = {r.get("card_id", ""): r for r in cards}
    seen_clip: set[str] = set()
    seen_wav: set[str] = set()
    card_splits: dict[str, set[str]] = defaultdict(set)

    for idx, row in enumerate(dataset, start=2):
        clip_id = row.get("clip_id", "")
        prefix = f"dataset.csv, строка {idx} ({clip_id or 'без clip_id'})"
        if not clip_id:
            errors.append(f"{prefix}: пустой clip_id")
        elif clip_id in seen_clip:
            errors.append(f"{prefix}: clip_id не уникален")
        seen_clip.add(clip_id)

        expected = plan_by_clip.get(clip_id)
        if expected is None:
            errors.append(f"{prefix}: clip_id отсутствует в plan.csv")
        else:
            for field in ("wav_path", "card_id", "category", "split"):
                if row.get(field, "") != expected.get(field, ""):
                    errors.append(
                        f"{prefix}: {field}='{row.get(field, '')}', "
                        f"в plan.csv ожидается '{expected.get(field, '')}'"
                    )

        card_id = row.get("card_id", "")
        card_splits[card_id].add(row.get("split", ""))
        card = card_by_id.get(card_id)
        if card is None:
            errors.append(f"{prefix}: карточка {card_id!r} отсутствует в cards.csv")
        else:
            for field in ("category", "split"):
                if row.get(field, "") != card.get(field, ""):
                    errors.append(
                        f"{prefix}: {field} не совпадает с cards.csv для {card_id}"
                    )

        if row.get("category", "") not in CLASS_ORDER:
            errors.append(f"{prefix}: неизвестный код category={row.get('category', '')!r}")
        if row.get("split", "") not in ("train", "test"):
            errors.append(f"{prefix}: split должен быть train или test")
        if not row.get("speaker_id", "").strip():
            errors.append(f"{prefix}: не заполнен speaker_id")
        if not row.get("transcript_manual", "").strip():
            errors.append(f"{prefix}: не заполнен transcript_manual")

        wav_rel = row.get("wav_path", "")
        if not wav_rel:
            errors.append(f"{prefix}: не заполнен wav_path")
        else:
            if wav_rel in seen_wav:
                errors.append(f"{prefix}: wav_path не уникален ({wav_rel})")
            seen_wav.add(wav_rel)
            wav_path = (root / wav_rel).resolve()
            try:
                wav_path.relative_to(root.resolve())
            except ValueError:
                errors.append(f"{prefix}: путь WAV выходит за пределы папки проекта")
                continue
            if not wav_path.is_file():
                errors.append(f"{prefix}: WAV не найден — {wav_rel}")
            else:
                for problem in check_wav(wav_path):
                    errors.append(f"{prefix}: {wav_rel}: {problem}")

    expected_ids = set(plan_by_clip)
    actual_ids = {r.get("clip_id", "") for r in dataset}
    for missing in sorted(expected_ids - actual_ids):
        errors.append(f"В dataset.csv отсутствует запись из plan.csv: {missing}")
    for card_id, splits in card_splits.items():
        if len(splits) > 1:
            errors.append(f"Карточка {card_id} встречается в нескольких частях выборки: {sorted(splits)}")

    counts: dict[tuple[str, str], int] = Counter(
        (r.get("split", ""), r.get("category", "")) for r in dataset
    )
    for split in ("train", "test"):
        split_total = sum(1 for r in dataset if r.get("split") == split)
        if split_total != 16:
            errors.append(f"В {split} должно быть 16 записей, найдено {split_total}")
        for category in CLASS_ORDER:
            count = counts[(split, category)]
            if count != 4:
                errors.append(
                    f"В {split} для класса {category} должно быть 4 записи, найдено {count}"
                )

    return dataset, cards, errors



# Воронов Арсений
# Распознавание речи (Vosk) и сбор базовой статистики.


def recognize_wav(wav_path: Path, model: Any) -> str:
    """Распознаёт один WAV. Новый KaldiRecognizer создаётся для каждого файла."""
    from vosk import KaldiRecognizer

    segments: list[str] = []
    with wave.open(str(wav_path), "rb") as wav:
        recognizer = KaldiRecognizer(model, wav.getframerate())
        recognizer.SetWords(False)
        while True:
            data = wav.readframes(4000)
            if not data:
                break
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()
                if text:
                    segments.append(text)
        # Обязательный финальный сегмент: в нём могут находиться последние слова.
        final_result = json.loads(recognizer.FinalResult())
        final_text = final_result.get("text", "").strip()
        if final_text:
            segments.append(final_text)
    return " ".join(segments).strip()


def package_version(package: str) -> str:
    try:
        if version is None:
            return "не определена"
        return version(package)
    except PackageNotFoundError:
        return "не установлена"


def speaker_summary(dataset: list[dict[str, str]]) -> tuple[str, set[str], set[str]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in dataset:
        counts[row["speaker_id"]][row["split"]] += 1
    lines = []
    for speaker in sorted(counts):
        lines.append(
            f"{speaker}: train={counts[speaker]['train']}, test={counts[speaker]['test']}"
        )
    train_speakers = {r["speaker_id"] for r in dataset if r["split"] == "train"}
    test_speakers = {r["speaker_id"] for r in dataset if r["split"] == "test"}
    return ("\n".join(lines) if lines else "нет данных", train_speakers, test_speakers)


# Моторин Михаил
# Формирование таблиц, матриц ошибок и извлечение ключевых слов.


def count_table(dataset: list[dict[str, str]]) -> str:
    lines = ["Класс | train | test", "---|---:|---:"]
    for code in CLASS_ORDER:
        n_train = sum(r["split"] == "train" and r["category"] == code for r in dataset)
        n_test = sum(r["split"] == "test" and r["category"] == code for r in dataset)
        lines.append(f"{CLASS_NAMES[code]} ({code}) | {n_train} | {n_test}")
    return "\n".join(lines)


def matrix_as_text(matrix: Any) -> str:
    header = "истинный\\предсказанный | " + " | ".join(CLASS_ORDER)
    rows = [header, "---|---:|---:|---:|---:"]
    for i, code in enumerate(CLASS_ORDER):
        rows.append(code + " | " + " | ".join(str(int(x)) for x in matrix[i]))
    return "\n".join(rows)


def confusion_explanations(matrix_manual: Any, matrix_asr: Any) -> str:
    found: list[tuple[int, str]] = []
    for label, matrix in (("ручной текст", matrix_manual), ("ASR-текст", matrix_asr)):
        for i, true_code in enumerate(CLASS_ORDER):
            for j, predicted_code in enumerate(CLASS_ORDER):
                if i != j and int(matrix[i][j]) > 0:
                    found.append((int(matrix[i][j]),
                                  f"{label}: {CLASS_NAMES[true_code]} -> {CLASS_NAMES[predicted_code]} "
                                  f"({int(matrix[i][j])})"))
    found.sort(key=lambda item: (-item[0], item[1]))
    if not found:
        return "Ошибочных классификаций в обеих матрицах нет."
    return "Наиболее частые неверные переходы (сначала чаще):\n" + "\n".join(
        f"- {description}" for _, description in found[:8]
    )


def candidate_words(text: str) -> str:
    tokens = re.findall(r"[а-яёa-z0-9]+", (text or "").lower())
    seen: list[str] = []
    for token in tokens:
        if len(token) >= 3 and token not in RUSSIAN_STOPWORDS and token not in seen:
            seen.append(token)
    return ", ".join(seen[:12]) if seen else "нет выраженных ключевых слов"



#  Филиповский Виталий
# Генерация полного текстового отчета по результатам ЛР.


def build_report(
    root: Path,
    dataset: list[dict[str, str]],
    predictions: list[dict[str, str]],
    manual_f1: float,
    asr_f1: float,
    matrix_manual: Any,
    matrix_asr: Any,
    changed: int,
    empty_asr: int,
    model_path: Path,
) -> str:
    speaker_text, train_speakers, test_speakers = speaker_summary(dataset)
    shared = train_speakers & test_speakers
    new_test_voices = test_speakers - train_speakers
    changed_rows = [r for r in predictions if r["pred_manual"] != r["pred_asr"]]
    manual_errors = [r for r in predictions if r["pred_manual"] != r["category"]]
    asr_errors = [r for r in predictions if r["pred_asr"] != r["category"]]

    ranked = sorted(
        predictions,
        key=lambda r: (
            0 if r["pred_manual"] != r["category"] else 1,
            0 if r["pred_manual"] != r["pred_asr"] else 1,
            r["clip_id"],
        ),
    )[:3]
    details: list[str] = []
    for number, row in enumerate(ranked, start=1):
        true_name = CLASS_NAMES[row["category"]]
        details.append(
            f"{number}. {row['clip_id']}\n"
            f"   Истинный класс: {true_name} ({row['category']})\n"
            f"   Ручной текст: {row['transcript_manual']}\n"
            f"   Автоматический текст Vosk: {row['transcript_asr'] or '[пустая расшифровка]'}\n"
            f"   Предсказание по ручному тексту: {CLASS_NAMES[row['pred_manual']]} ({row['pred_manual']})\n"
            f"   Предсказание по ASR-тексту: {CLASS_NAMES[row['pred_asr']]} ({row['pred_asr']})\n"
            f"   Слова для анализа: ручной текст — {candidate_words(row['transcript_manual'])}; "
            f"ASR — {candidate_words(row['transcript_asr'])}. "
            f"Это лексические подсказки для ручного разбора, а не доказательство причины решения модели."
        )

    changed_text = ", ".join(
        f"{r['clip_id']} ({r['pred_manual']} -> {r['pred_asr']})" for r in changed_rows
    ) or "нет"
    shared_text = ", ".join(sorted(shared)) or "нет"
    new_text = ", ".join(sorted(new_test_voices)) or "нет"
    overlap_conclusion = (
        "Все дикторы из test встречались в train; эксперимент не позволяет оценить качество "
        "на полностью новых голосах."
        if test_speakers and not new_test_voices
        else "В test есть дикторы, не встречавшиеся в train: " + new_text + "."
    )

    # Формируем умный финальный вывод
    if asr_f1 < manual_f1:
        final_conclusion = (
            f"Итоговый вывод: Автоматическая расшифровка Vosk привела к снижению качества классификации "
            f"по сравнению с ручным текстом (Macro-F1 упал с {manual_f1:.2f} до {asr_f1:.2f}). "
            f"Ошибки распознавания (пропуск или искажение ключевых слов, таких как «бронь», «отмена», «заезд») "
            f"напрямую влияют на точность работы модели. В частности, смена класса у {changed} клипов "
            f"демонстрирует уязвимость пайплайна к качеству ASR."
        )
    elif asr_f1 == manual_f1:
        final_conclusion = (
            f"Итоговый вывод: Качество классификации на автоматических расшифровках оказалось на уровне ручного текста "
            f"(Macro-F1 = {manual_f1:.2f}). Несмотря на ошибки распознавания, TF-IDF и логистическая регрессия "
            f"смогли выделить ключевые слова и верно определить класс для всех или почти всех клипов."
        )
    else:
        final_conclusion = (
            f"Итоговый вывод: Качество на ASR-тексте оказалось даже выше, чем на ручном (Macro-F1 = {asr_f1:.2f} против {manual_f1:.2f}). "
            f"Это может быть связано с тем, что модель Vosk отбрасывает лишние слова и шум, оставляя только ключевые маркеры темы, "
            f"что помогает классификатору принимать более точные решения."
        )

    lines = [
        "ЛР № 4. Голосовая диспетчерская",
        "Группа и участники: МТ-202 – S01 Васильев Андрей, Ветин Константин, S02 Воронов Арсений, S03 Моторин Михаил, Филиповский Виталий, Тагильцева Дарья.",
        f"Номер и название варианта: {VARIANT_NAME}",
        "",
        "1. Данные",
        f"Всего WAV: {len(dataset)}; train: {sum(r['split']=='train' for r in dataset)}; "
        f"test: {sum(r['split']=='test' for r in dataset)}.",
        "Количество записей по классам:",
        count_table(dataset),
        "",
        f"Количество дикторов: {len(train_speakers | test_speakers)}.",
        "Записи по дикторам (train/test):",
        speaker_text,
        f"Общие дикторы train и test: {shared_text}.",
        "Аудит: пройдены проверки наличия и формата WAV (PCM 16 bit, mono, 16000 Hz), "
        "полноты полей, уникальности clip_id/wav_path, совпадения dataset.csv с plan.csv и "
        "cards.csv, баланса классов и разделения карточек.",
        "",
        "2. Метод",
        f"Python: {sys.version.split()[0]}; scikit-learn: {package_version('scikit-learn')}; "
        f"Vosk: {package_version('vosk')}.",
        f"Модель распознавания: vosk-model-small-ru-0.22 (путь: {model_path}).",
        "Нормализация обоих типов текста: нижний регистр; знаки пунктуации заменены пробелами; "
        "последовательности пробелов схлопнуты. Пустая ASR-строка остаётся пустой.",
        "TF-IDF: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=False). "
        "Логистическая регрессия: LogisticRegression(C=1.0, max_iter=2000, random_state=42).",
        "TF-IDF и классификатор обучены только на transcript_manual 16 записей train. "
        "На test тот же обученный конвейер применён сначала к ручным текстам, затем к ASR-текстам; "
        "модель повторно не обучалась.",
        "",
        "3. Результаты на одних и тех же 16 клипах",
        f"Macro-F1 для ручного текста: {manual_f1:.4f}",
        f"Macro-F1 для автоматического текста: {asr_f1:.4f}",
        f"Разница (автоматический минус ручной): {asr_f1 - manual_f1:+.4f}",
        f"Число записей со сменой категории: {changed}",
        f"Число пустых автоматических расшифровок: {empty_asr}",
        "Матрица ошибок для ручного текста (строки — истинный класс, столбцы — предсказанный):",
        matrix_as_text(matrix_manual),
        "Матрица ошибок для автоматического текста:",
        matrix_as_text(matrix_asr),
        confusion_explanations(matrix_manual, matrix_asr),
        "",
        "4. Разбор трёх клипов",
        *details,
        "",
        "5. Вывод",
        f"После распознавания предсказание поменялось у {changed} из 16 записей: {changed_text}.",
        f"Ошибки на ручном тексте: {len(manual_errors)} из 16; ошибки на ASR-тексте: {len(asr_errors)} из 16.",
        overlap_conclusion,
        final_conclusion, # <-- Использован новый умный вывод
    ]
    return "\n".join(lines) + "\n"



# Тагильцева Дарья

def run(root: Path, model_path: Path, check_only: bool = False) -> int:
    dataset, _cards, errors = validate_project(root)
    if errors:
        print("Проверка датасета не пройдена. Исправьте перечисленные проблемы:\n")
        for error in errors:
            print(f"- {error}")
        print(f"\nВсего замечаний: {len(errors)}")
        return 1

    print("Аудит пройден: 32 WAV, 16 train и 16 test; по 4 записи каждого класса в каждой части.")
    if check_only:
        print("Проверка завершена. Для эксперимента запустите скрипт без --check-only.")
        return 0

    if not model_path.is_dir() or not (model_path / "am").exists() or not (model_path / "conf").exists():
        print(
            "Не найдена модель Vosk. Скачайте vosk-model-small-ru-0.22 и распакуйте её так, "
            f"чтобы были папки am и conf: {model_path}",
            file=sys.stderr,
        )
        return 2

    try:
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        print(f"Загрузка модели Vosk: {model_path}")
        vosk_model = Model(str(model_path))
    except Exception as exc:
        print(f"Не удалось загрузить модель Vosk: {exc}", file=sys.stderr)
        return 2

    test_rows = [r for r in dataset if r["split"] == "test"]
    asr_by_clip: dict[str, str] = {}
    for index, row in enumerate(test_rows, start=1):
        wav_path = (root / row["wav_path"]).resolve()
        try:
            transcript = recognize_wav(wav_path, vosk_model)
        except Exception as exc:
            print(f"Ошибка распознавания {row['clip_id']} ({wav_path}): {exc}", file=sys.stderr)
            return 3
        asr_by_clip[row["clip_id"]] = transcript
        print(f"Vosk: {index:02d}/16 — {row['clip_id']}: {transcript or '[пусто]'}")

    train_rows = [r for r in dataset if r["split"] == "train"]
    y_train = [r["category"] for r in train_rows]
    x_train = [normalize_text(r["transcript_manual"]) for r in train_rows]
    x_manual_test = [normalize_text(r["transcript_manual"]) for r in test_rows]
    raw_asr_test = [asr_by_clip[r["clip_id"]] for r in test_rows]
    x_asr_test = [normalize_text(text) for text in raw_asr_test]
    y_true = [r["category"] for r in test_rows]

    # Единственное обучение: только на ручных расшифровках train.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, lowercase=False,
        )),
        ("classifier", LogisticRegression(
            C=1.0, max_iter=2000, random_state=42,
        )),
    ])
    try:
        pipeline.fit(x_train, y_train)
        pred_manual = pipeline.predict(x_manual_test).tolist()
        # Та же модель и тот же TF-IDF, без повторного fit.
        pred_asr = pipeline.predict(x_asr_test).tolist()
    except Exception as exc:
        print(f"Ошибка обучения или классификации: {exc}", file=sys.stderr)
        return 4

    prediction_rows: list[dict[str, str]] = []
    for row, asr_text, manual_pred, asr_pred in zip(
        test_rows, raw_asr_test, pred_manual, pred_asr
    ):
        prediction_rows.append({
            "clip_id": row["clip_id"],
            "category": row["category"],
            "transcript_manual": row["transcript_manual"],
            "transcript_asr": asr_text,
            "pred_manual": str(manual_pred),
            "pred_asr": str(asr_pred),
        })

    manual_score = f1_score(y_true, pred_manual, labels=CLASS_ORDER,
                            average="macro", zero_division=0)
    asr_score = f1_score(y_true, pred_asr, labels=CLASS_ORDER,
                         average="macro", zero_division=0)
    matrix_manual = confusion_matrix(y_true, pred_manual, labels=CLASS_ORDER)
    matrix_asr = confusion_matrix(y_true, pred_asr, labels=CLASS_ORDER)
    changed = sum(a != b for a, b in zip(pred_manual, pred_asr))
    empty_asr = sum(not text.strip() for text in raw_asr_test)

    write_csv(root / "predictions.csv", PREDICTION_FIELDS, prediction_rows)
    matrix_fields = ["true_category", *CLASS_ORDER]
    matrix_manual_rows = [
        {"true_category": code, **{CLASS_ORDER[j]: int(matrix_manual[i][j])
                                    for j in range(len(CLASS_ORDER))}}
        for i, code in enumerate(CLASS_ORDER)
    ]
    matrix_asr_rows = [
        {"true_category": code, **{CLASS_ORDER[j]: int(matrix_asr[i][j])
                                    for j in range(len(CLASS_ORDER))}}
        for i, code in enumerate(CLASS_ORDER)
    ]
    write_csv(root / "confusion_manual.csv", matrix_fields, matrix_manual_rows)
    write_csv(root / "confusion_asr.csv", matrix_fields, matrix_asr_rows)

    report = build_report(
        root, dataset, prediction_rows, float(manual_score), float(asr_score),
        matrix_manual, matrix_asr, changed, empty_asr, model_path,
    )
    (root / "report.txt").write_text(report, encoding="utf-8")

    print("\nГотово. Созданы файлы:")
    for name in ("predictions.csv", "confusion_manual.csv", "confusion_asr.csv", "report.txt"):
        print(f"- {root / name}")
    print(f"Macro-F1 manual: {manual_score:.4f}")
    print(f"Macro-F1 ASR:    {asr_score:.4f}")
    print(f"Смена предсказания: {changed}/16; пустых ASR: {empty_asr}/16")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ЛР №4: бронирование гостиниц — Vosk + TF-IDF + логистическая регрессия"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent,
        help="папка проекта (по умолчанию — папка main.py)",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/vosk-model-small-ru-0.22"),
        help="путь к распакованной русской модели Vosk",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="проверить dataset.csv и WAV, не запускать Vosk и классификатор",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    model_path = args.model if args.model.is_absolute() else (root / args.model).resolve()
    return run(root, model_path, check_only=args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())