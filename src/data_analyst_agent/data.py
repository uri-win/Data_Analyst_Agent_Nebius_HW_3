"""Bitext customer-support dataset loader.

Downloads the dataset from HuggingFace on first use and caches it as a local
parquet file so subsequent runs are instant. All tool functions read from the
DataFrame returned by `get_dataframe()`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CACHE_PATH = Path(".cache") / "bitext_customer_support.parquet"

# The Bitext dataset exposes these columns. We rely on them by name.
EXPECTED_COLUMNS = {"instruction", "category", "intent", "response"}


def _download_to_cache() -> pd.DataFrame:
    """Pull the dataset from HuggingFace and write a parquet cache."""
    from datasets import load_dataset  # imported lazily so module import stays cheap

    ds = load_dataset(DATASET_NAME, split="train")
    df = ds.to_pandas()
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Bitext dataset is missing expected columns: {missing}. "
            f"Got: {list(df.columns)}"
        )
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PATH, index=False)
    return df


@lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Return the Bitext dataset as a pandas DataFrame.

    Reads from a local parquet cache when present, otherwise downloads.
    The result is memoized for the lifetime of the process.
    """
    if CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)
    return _download_to_cache()


def dataset_stats() -> dict[str, int]:
    """Quick top-level counts, used by the CLI banner."""
    df = get_dataframe()
    return {
        "rows": len(df),
        "categories": df["category"].nunique(),
        "intents": df["intent"].nunique(),
    }
