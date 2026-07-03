import argparse
import csv
import json
from datetime import date
from pathlib import Path


TEXT_FIELDS = ("text", "tweet_text", "full_text", "content", "comment", "body")
SENTIMENT_FIELDS = ("sentiment", "label", "polarity", "class")
DATE_FIELDS = ("date", "created_at", "createdAt", "timestamp", "time")
PLATFORM_FIELDS = ("platform", "source")
LIKE_FIELDS = ("likes", "like_count", "favorite_count", "favorites")
SHARE_FIELDS = ("shares", "retweet_count", "retweets", "reposts")
SENTIMENT_MAP = {
    "positive": "Positive",
    "pos": "Positive",
    "1": "Positive",
    "negative": "Negative",
    "neg": "Negative",
    "0": "Negative",
    "-1": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
    "2": "Neutral",
}


def pick_value(row, fields):
    for field in fields:
        value = row.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def normalize_sentiment(value):
    return SENTIMENT_MAP.get(str(value).strip().lower(), "")


def normalize_date(value):
    if not value:
        return date.today().isoformat()
    return value[:10]


def normalize_int(value):
    try:
        return str(int(float(str(value).strip())))
    except (TypeError, ValueError):
        return "0"


def load_json_records(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("data", "results", "tweets", "items", "rows"):
            value = raw.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [raw]
    return []


def load_jsonl_records(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    return rows


def load_csv_records(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_records(path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv_records(path)
    if suffix in {".jsonl", ".ndjson"}:
        return load_jsonl_records(path)
    if suffix == ".json":
        return load_json_records(path)
    raise ValueError("Use a CSV, JSON, JSONL, or NDJSON TweetClaw export.")


def convert_rows(records, brand, default_sentiment):
    rows = []
    skipped = 0
    for index, record in enumerate(records, start=1):
        comment = pick_value(record, TEXT_FIELDS)
        sentiment = normalize_sentiment(pick_value(record, SENTIMENT_FIELDS))
        if not sentiment and default_sentiment:
            sentiment = default_sentiment
        if not comment or not sentiment:
            skipped += 1
            continue
        rows.append(
            {
                "comment_id": str(index),
                "date": normalize_date(pick_value(record, DATE_FIELDS)),
                "platform": pick_value(record, PLATFORM_FIELDS) or "Twitter",
                "brand": brand,
                "comment": comment,
                "likes": normalize_int(pick_value(record, LIKE_FIELDS)),
                "shares": normalize_int(pick_value(record, SHARE_FIELDS)),
                "sentiment": sentiment,
            }
        )
    return rows, skipped


def write_rows(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("comment_id", "date", "platform", "brand", "comment", "likes", "shares", "sentiment")
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Convert a TweetClaw export into data/raw/social_media_comments.csv."
    )
    parser.add_argument("input", type=Path, help="TweetClaw CSV, JSON, JSONL, or NDJSON export")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/social_media_comments.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--brand", default="TweetClaw", help="Brand value for imported rows")
    parser.add_argument(
        "--default-sentiment",
        choices=("Positive", "Negative", "Neutral"),
        help="Use this label for unlabeled rows instead of skipping them",
    )
    args = parser.parse_args()

    rows, skipped = convert_rows(load_records(args.input), args.brand, args.default_sentiment)
    write_rows(rows, args.output)
    print(f"Converted {len(rows)} rows to {args.output}. Skipped {skipped} rows.")


if __name__ == "__main__":
    main()
