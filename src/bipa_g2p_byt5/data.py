"""Carregamento, limpeza e split dos dados multidialetais."""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from datasets import Dataset, DatasetDict

from .config import MAP_TAGS_DIALETO
from .utils import normalize_ipa, tag_dialeto


def load_dataset(path: str) -> pd.DataFrame:
    """Carrega o TSV do BIPA e aplica mapeamento de dialetos."""
    df = pd.read_csv(path, sep="\t", header=0, names=["dialeto", "palavra", "phonema"])
    df["tag_dialeto"] = df["dialeto"].replace(MAP_TAGS_DIALETO)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza basica: remove nulos, normaliza e deduplica."""
    df = df.dropna(subset=["palavra", "phonema"]).copy()
    df["palavra"] = df["palavra"].astype(str).str.strip().str.lower()
    df["phonema"] = df["phonema"].astype(str).map(normalize_ipa)
    df = df.drop_duplicates(
        subset=["tag_dialeto", "palavra", "phonema"], keep="first"
    ).reset_index(drop=True)
    df = df[(df["palavra"].str.len() > 0) & (df["phonema"].str.len() > 0)]
    return df


def build_phonema_lookup(df: pd.DataFrame) -> dict:
    """Cria lookup O(1) de (dialeto, palavra) -> [lista de variacoes foneticas]."""
    return df.groupby(["tag_dialeto", "palavra"])["phonema"].agg(list).to_dict()


def stratified_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split estratificado por grupos para evitar vazamento entre treino/dev/test.

    Grupo = (dialeto, palavra): mantem juntas todas as variacoes foneticas
    da mesma palavra no mesmo dialeto.

    Returns:
        (train, dev, test)
    """
    df_split = df.copy()

    df_split["len"] = df_split["palavra"].str.len().clip(upper=30)
    df_split["stratify_key"] = (
        df_split["tag_dialeto"].astype(str) + "_len_" + df_split["len"].astype(str)
    )

    key_counts = df_split["stratify_key"].value_counts()
    rare_keys = key_counts[key_counts < 10].index

    df_split["stratify_key_safe"] = df_split["stratify_key"].copy()
    df_split.loc[df_split["stratify_key"].isin(rare_keys), "stratify_key_safe"] = (
        "RARE_" + df_split["tag_dialeto"].astype(str)
    )

    final_counts = df_split["stratify_key_safe"].value_counts()
    still_rare = final_counts[final_counts < 2].index
    if len(still_rare) > 0:
        df_split.loc[
            df_split["stratify_key_safe"].isin(still_rare), "stratify_key_safe"
        ] = "VERY_RARE"

    df_split["_group_key"] = (
        df_split["tag_dialeto"].astype(str) + "||" + df_split["palavra"].astype(str)
    )

    min_class_count = df_split["stratify_key_safe"].value_counts().min()
    n_splits_test = min(10, int(min_class_count))
    if n_splits_test < 2:
        raise ValueError(
            "Classes insuficientes para estratificacao em grupos (n_splits_test < 2)."
        )

    sgkf_test = StratifiedGroupKFold(
        n_splits=n_splits_test, shuffle=True, random_state=seed
    )
    train_dev_idx, test_idx = next(
        sgkf_test.split(
            df_split,
            y=df_split["stratify_key_safe"],
            groups=df_split["_group_key"],
        )
    )

    train_dev = df_split.iloc[train_dev_idx].copy()
    test = df_split.iloc[test_idx].copy()

    min_class_count_dev = train_dev["stratify_key_safe"].value_counts().min()
    n_splits_dev = min(9, int(min_class_count_dev))
    if n_splits_dev < 2:
        raise ValueError(
            "Classes insuficientes para estratificacao em grupos (n_splits_dev < 2)."
        )

    sgkf_dev = StratifiedGroupKFold(
        n_splits=n_splits_dev, shuffle=True, random_state=seed
    )
    train_idx, dev_idx = next(
        sgkf_dev.split(
            train_dev,
            y=train_dev["stratify_key_safe"],
            groups=train_dev["_group_key"],
        )
    )

    train = train_dev.iloc[train_idx].copy()
    dev = train_dev.iloc[dev_idx].copy()

    for _df in (train, dev, test):
        _df.drop(
            columns=["_group_key", "len", "stratify_key", "stratify_key_safe"],
            inplace=True,
            errors="ignore",
        )

    return train, dev, test


def prepare_dataset_multidialect(df_split: pd.DataFrame) -> pd.DataFrame:
    """Formata DataFrame para treino: cria coluna 'text' com tag + palavra."""
    df_out = df_split.copy()
    df_out["text"] = df_out["tag_dialeto"].map(tag_dialeto) + " " + df_out["palavra"]
    df_out = df_out[["text", "phonema"]].rename(columns={"phonema": "labels"})
    return df_out


def create_hf_datasets(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
) -> DatasetDict:
    """Cria DatasetDict do HuggingFace a partir dos splits."""
    train_data = prepare_dataset_multidialect(train)
    dev_data = prepare_dataset_multidialect(dev)
    test_data = prepare_dataset_multidialect(test)

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_data[["text", "labels"]]),
            "validation": Dataset.from_pandas(dev_data[["text", "labels"]]),
            "test": Dataset.from_pandas(test_data[["text", "labels"]]),
        }
    )


def tokenize_datasets(ds: DatasetDict, tokenizer, max_in: int, max_out: int) -> DatasetDict:
    """Tokeniza o DatasetDict usando o tokenizer fornecido."""

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["text"],
            max_length=max_in,
            truncation=True,
        )
        labels = tokenizer(
            batch["labels"],
            max_length=max_out,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)
