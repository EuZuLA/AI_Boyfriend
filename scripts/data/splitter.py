"""分层划分 train / val / test。"""

from __future__ import annotations

import random
from collections import defaultdict

from scripts.data.schema import DialogueSample


def stratified_split(
    samples: list[DialogueSample],
    *,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    stratify_by: str = "scene",
) -> dict[str, list[DialogueSample]]:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("划分比例之和必须为 1")

    rng = random.Random(seed)
    buckets: dict[str, list[DialogueSample]] = defaultdict(list)

    for sample in samples:
        if stratify_by == "scene":
            key = sample.scene()
        else:
            key = str(sample.metadata.get(stratify_by, "unknown"))
        buckets[key].append(sample)

    train: list[DialogueSample] = []
    val: list[DialogueSample] = []
    test: list[DialogueSample] = []

    for group_samples in buckets.values():
        group = list(group_samples)
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            train.extend(group)
            continue
        if n == 2:
            train.append(group[0])
            test.append(group[1])
            continue

        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_test + n_val >= n:
            n_val = 1
            n_test = 1

        n_train = n - n_val - n_test
        if n_train < 1:
            n_train = max(1, n - 2)
            n_val = 1 if n - n_train >= 1 else 0
            n_test = n - n_train - n_val

        train.extend(group[:n_train])
        val.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return {"train": train, "val": val, "test": test}
