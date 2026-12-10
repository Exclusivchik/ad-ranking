"""Упаковать полный CSV прогнозов в компактный текст для Stepik."""
import argparse
import base64
import csv
import gzip
import hashlib
import math
import struct
import zlib
from itertools import groupby
from pathlib import Path

CANDIDATE_KEY = ["search_id", "item_id"]
HEADER = "BOOTCAMP-TOP10-1"
CUTOFF = 10


def index_format(largest_search):
    if largest_search <= 256:
        return "B"
    if largest_search <= 65536:
        return "H"
    return "I"


def encode_submission(test_id, indices):
    encoded = base64.b64encode(zlib.compress(indices, level=9)).decode("ascii")
    return f"{HEADER}\n{test_id}\n{encoded}\n"


def read_candidates(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(CANDIDATE_KEY).issubset(reader.fieldnames or ()):
            raise ValueError("В test нужны колонки search_id и item_id")
        return sorted(key for key, _ in read_unique_keys(reader))


def read_unique_keys(reader):
    seen = set()
    for row in reader:
        key = tuple(row[name] for name in CANDIDATE_KEY)
        if not all(key):
            raise ValueError("Ожидаются непустые идентификаторы")
        if key in seen:
            raise ValueError("Пара search_id,item_id повторяется")
        seen.add(key)
        yield key, row
    if not seen:
        raise ValueError("Ожидается хотя бы одна пара search_id,item_id")


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if sorted(reader.fieldnames or ()) != sorted([*CANDIDATE_KEY, "score"]):
            raise ValueError("Ожидаются ровно три колонки: search_id,item_id,score")
        predictions = {}
        for key, row in read_unique_keys(reader):
            try:
                score = float(row["score"])
            except (TypeError, ValueError):
                score = math.nan
            if not math.isfinite(score):
                raise ValueError("Каждый score должен быть конечным числом")
            predictions[key] = score
        return predictions


def pack_submission(candidates, predictions):
    if len(candidates) != len(predictions):
        raise ValueError("Число пар в ответе отличается от test")
    digest = hashlib.sha256()
    positions = []
    largest_search = 0
    for search_id, entries in groupby(candidates, key=lambda pair: pair[0]):
        group = list(entries)
        largest_search = max(largest_search, len(group))
        ranked = []
        for position, key in enumerate(group):
            item_id = key[1]
            digest.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8"))
            if key not in predictions:
                raise ValueError("Наборы пар в test и ответе различаются")
            ranked.append((-predictions[key], item_id, position))
        positions.extend(position for _, _, position in sorted(ranked)[:CUTOFF])

    indices = struct.pack(f"<{len(positions)}{index_format(largest_search)}", *positions)
    return encode_submission(digest.hexdigest(), indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        compact = pack_submission(read_candidates(args.candidates), read_predictions(args.submission))
        with args.output.open("x", encoding="ascii") as output:
            output.write(compact)
    except (ValueError, OSError, EOFError, csv.Error) as error:
        parser.exit(1, f"Ошибка упаковки: {error}\n")
    print(f"{args.output}: {len(compact):,} bytes")


if __name__ == "__main__":
    main()
