NORMAL_LABEL = 0
SUSPICIOUS_LABEL = 1


LABEL_NAMES = {
    NORMAL_LABEL: "Обычная активность",
    SUSPICIOUS_LABEL: "Подозрительная активность",
}


LABEL_KEYS = {
    NORMAL_LABEL: "normal",
    SUSPICIOUS_LABEL: "suspicious",
}


def get_label_name(label: int) -> str:
    """Return a human-readable class name."""

    if label not in LABEL_NAMES:
        raise ValueError(f"Unknown class label: {label}")

    return LABEL_NAMES[label]
