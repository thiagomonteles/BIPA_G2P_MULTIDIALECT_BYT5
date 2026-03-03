"""Avaliacao: PER minimo por dialeto, avaliacao em batch."""

import numpy as np
import pandas as pd
import torch
import tqdm

from .training import per_list, per_min
from .utils import tag_dialeto
from .data import build_phonema_lookup


def evaluate_with_min_per_batch(
    test_df: pd.DataFrame,
    df_original: pd.DataFrame,
    model,
    tokenizer,
    phonema_lookup: dict | None = None,
    max_out: int = 35,
    dialeto_filter: str | None = None,
    batch_size: int = 96,
) -> tuple[dict, list, list, list]:
    """Avalia modelo usando PER MINIMO em batch, considerando todas as variacoes foneticas.

    Args:
        test_df: DataFrame com dados de teste.
        df_original: DataFrame original com todas as variacoes.
        model: modelo treinado.
        tokenizer: tokenizer.
        phonema_lookup: dict (dialeto, palavra) -> [variacoes]. Se None, sera construido.
        max_out: tamanho maximo de output.
        dialeto_filter: filtrar por dialeto especifico (opcional).
        batch_size: tamanho do batch.

    Returns:
        (results_dict, predictions, all_variations, per_min_scores)
    """
    if dialeto_filter:
        test_filtered = test_df[test_df["tag_dialeto"] == dialeto_filter].copy()
    else:
        test_filtered = test_df.copy()

    if phonema_lookup is None:
        phonema_lookup = build_phonema_lookup(df_original)

    unique_words = test_filtered[["tag_dialeto", "palavra"]].drop_duplicates()

    batch_inputs: list[str] = []
    batch_variations: list[list[str]] = []

    for _, row in unique_words.iterrows():
        dialeto = row["tag_dialeto"]
        palavra = row["palavra"]
        variations = phonema_lookup.get((dialeto, palavra), [])
        if not variations:
            continue
        dialeto_tag = tag_dialeto(dialeto)
        batch_inputs.append(f"{dialeto_tag} {palavra}")
        batch_variations.append(variations)

    predictions: list[str] = []
    all_variations: list[list[str]] = []
    per_min_scores: list[float] = []
    per_standard_scores: list[float] = []

    model.eval()
    for i in range(0, len(batch_inputs), batch_size):
        batch = batch_inputs[i : i + batch_size]
        batch_vars = batch_variations[i : i + batch_size]

        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_out,
                num_beams=6,
                early_stopping=True,
            )

        batch_preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for pred, variations in zip(batch_preds, batch_vars):
            per_min_score = per_min(pred, variations)
            per_standard_score = per_list(pred, variations[0])
            predictions.append(pred)
            all_variations.append(variations)
            per_min_scores.append(per_min_score)
            per_standard_scores.append(per_standard_score)

    if not per_min_scores:
        return (
            {"PER_min": 1.0, "PER_standard": 1.0, "num_examples": 0, "num_perfect": 0},
            [],
            [],
            [],
        )

    results = {
        "PER_min": float(np.mean(per_min_scores)),
        "PER_standard": float(np.mean(per_standard_scores)),
        "num_examples": len(predictions),
        "num_perfect": sum(1 for s in per_min_scores if s == 0.0),
    }
    return results, predictions, all_variations, per_min_scores


def evaluate_all_dialects(
    test_df: pd.DataFrame,
    df_original: pd.DataFrame,
    model,
    tokenizer,
    phonema_lookup: dict | None = None,
    max_out: int = 35,
    batch_size: int = 96,
) -> dict[str, dict]:
    """Avalia cada dialeto separadamente com PER MINIMO.

    Returns:
        dict dialeto -> results_dict
    """
    if phonema_lookup is None:
        phonema_lookup = build_phonema_lookup(df_original)

    dialect_results = {}

    for dialeto in tqdm.tqdm(sorted(test_df["tag_dialeto"].unique())):
        results, preds, variations, scores = evaluate_with_min_per_batch(
            test_df,
            df_original,
            model,
            tokenizer,
            phonema_lookup=phonema_lookup,
            max_out=max_out,
            dialeto_filter=dialeto,
            batch_size=batch_size,
        )
        dialect_results[dialeto] = results
        print(
            f"{dialeto}: "
            f"PER_min={results['PER_min']:.4f} | "
            f"PER_std={results['PER_standard']:.4f} | "
            f"N={results['num_examples']}"
        )

    return dialect_results
