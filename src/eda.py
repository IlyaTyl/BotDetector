"""Generate descriptive reports using only training text content."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import REPORTS_DIR, FIGURES_DIR
from src.labels import LABEL_NAMES
from src.split_dataset import load_splits
from src.text_features import build_feature_frame, top_words


def summarize(train: pd.DataFrame) -> dict:
    features = build_feature_frame(train)
    numeric = [col for col in features.columns if col not in ("id", "label", "category", "template_id")]
    return {
        "scope": "train",
        "rows": len(train),
        "classes": {str(k): int(v) for k, v in train["label"].value_counts().sort_index().items()},
        "statistics_by_label": {
            str(label): features.loc[features["label"] == label, numeric].agg(["mean", "median", "min", "max", "std"]).round(6).to_dict()
            for label in sorted(train["label"].unique())
        },
        "top_words_by_label": {str(label): top_words(train.loc[train["label"] == label, "text"]) for label in sorted(train["label"].unique())},
    }


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_report(train: pd.DataFrame, reports_dir: Path = REPORTS_DIR,
                    figures_dir: Path = FIGURES_DIR) -> dict:
    reports_dir, figures_dir = Path(reports_dir), Path(figures_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(train)
    (reports_dir / "eda.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    features = build_feature_frame(train)
    features.to_csv(reports_dir / "train_text_features.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    display = features.assign(**{"Класс": features["label"].map(LABEL_NAMES)})
    sns.set_theme(style="whitegrid", font="DejaVu Sans")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=display, x="Класс", color="#4c72b0", ax=ax)
    ax.set(title="Распределение классов (Train)", xlabel="", ylabel="Публикации")
    _save(fig, figures_dir / "class_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    counts = pd.crosstab(train["category"], train["label"]).rename(columns=LABEL_NAMES)
    counts.plot.barh(ax=ax)
    ax.set(title="Распределение тематик (Train)", xlabel="Публикации", ylabel="")
    _save(fig, figures_dir / "category_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=display, x="char_count", hue="Класс", bins=20, element="step", common_norm=False, stat="probability", ax=ax)
    ax.set(title="Длина публикаций (Train)", xlabel="Символы", ylabel="Доля публикаций")
    _save(fig, figures_dir / "text_length_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=display, x="word_count", hue="Класс", discrete=True, element="step", common_norm=False, stat="probability", ax=ax)
    ax.set(title="Количество слов (Train)", xlabel="Слова", ylabel="Доля публикаций")
    _save(fig, figures_dir / "word_count_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    punct = features.groupby("label")[["exclamation_count", "question_count"]].mean().rename(index=LABEL_NAMES, columns={"exclamation_count": "!", "question_count": "?"})
    punct.plot.bar(ax=ax, rot=0)
    ax.set(title="Среднее количество знаков пунктуации (Train)", xlabel="", ylabel="Знаков на публикацию")
    _save(fig, figures_dir / "punctuation.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ratios = features.groupby("label")[["uppercase_ratio", "repeated_word_ratio"]].mean().rename(index=LABEL_NAMES, columns={"uppercase_ratio": "Заглавные буквы", "repeated_word_ratio": "Повторные слова"})
    ratios.plot.bar(ax=ax, rot=0)
    ax.set(title="Средние доли заглавных букв и повторных слов (Train)", xlabel="", ylabel="Доля")
    _save(fig, figures_dir / "style_features.png")

    for label, words in summary["top_words_by_label"].items():
        fig, ax = plt.subplots(figsize=(8, 6))
        pd.Series(words).sort_values().plot.barh(ax=ax)
        ax.set(title=f"Частотность слов: {LABEL_NAMES[int(label)]} (Train)", xlabel="Количество употреблений", ylabel="")
        _save(fig, figures_dir / f"top_words_{label}.png")
    return summary


def main() -> None:
    summary = generate_report(load_splits()["train"])
    print(f"EDA завершён: {summary['rows']} обучающих публикаций. Отчёт: {REPORTS_DIR / 'eda.json'}")


if __name__ == "__main__":
    main()
