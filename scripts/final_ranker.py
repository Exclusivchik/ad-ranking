"""Fit the two final rankers and reproduce their history-dependent blend."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoostRanker, Pool

from scripts.pack_submission import pack_submission, read_candidates, read_predictions
from scripts.ranking_features import (
    BASE_FEATURES, CATEGORICAL, DATA, FEATURE_SETS, KEY, ROOT, TEXT,
    add_idf, prepare_training, read_data,
)


def fit_ranker(training, features):
    pool = Pool(
        training[features],
        label=training["target"],
        group_id=training["search_id"],
        cat_features=CATEGORICAL,
    )
    ranker = CatBoostRanker(
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=3",
        iterations=180,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        thread_count=6,
        verbose=False,
        allow_writing_files=False,
    )
    return ranker.fit(pool)


def history_blend(candidates):
    groups = candidates.groupby("search_id", sort=False)
    ranks = groups[["idf", "text"]].rank(pct=True)
    history = groups["user_views_7d"].transform("median")
    text_weight = np.where(history.le(20), 0.25, 0.5)
    return (1 - text_weight) * ranks["idf"] + text_weight * ranks["text"]


def main():
    print("Preparing training features and BM25 vocabulary", flush=True)
    training, idf, average_length = prepare_training()
    models = {}
    for name, features in FEATURE_SETS.items():
        print(f"Fitting {name} ranker on {len(training):,} candidates", flush=True)
        models[name] = fit_ranker(training, features)
    del training

    print("Scoring test candidates", flush=True)
    test = read_data("test.csv", KEY + BASE_FEATURES + TEXT)
    test = add_idf(test.sort_values(KEY), idf, average_length)
    for name, model in models.items():
        test[name] = model.predict(test[FEATURE_SETS[name]])
    predictions = test[KEY].assign(score=history_blend(test))

    raw = ROOT / "submissions" / "raw" / "structure-ensemble-submission.csv"
    packed = ROOT / "submissions" / "packed" / "structure-ensemble-top10.txt"
    raw.parent.mkdir(parents=True, exist_ok=True)
    packed.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw.parent) as temp_raw, TemporaryDirectory(dir=packed.parent) as temp_packed:
        csv_path = Path(temp_raw) / raw.name
        text_path = Path(temp_packed) / packed.name
        predictions.to_csv(csv_path, index=False)
        artifact = pack_submission(read_candidates(DATA / "test.csv"), read_predictions(csv_path))
        with text_path.open("w", encoding="ascii") as output:
            output.write(artifact)
        csv_path.replace(raw)
        text_path.replace(packed)
    print(f"Saved {len(predictions):,} scores in {raw.relative_to(ROOT)}")
    print(f"Saved {packed.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
