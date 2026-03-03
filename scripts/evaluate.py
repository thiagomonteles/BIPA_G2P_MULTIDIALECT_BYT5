"""Script de avaliacao do modelo G2P treinado."""

import argparse

import pandas as pd
import yaml

from bipa_g2p_byt5.config import MAX_OUTPUT_LENGTH
from bipa_g2p_byt5.utils import set_seed_deterministic
from bipa_g2p_byt5.data import load_dataset, clean_dataset, build_phonema_lookup, stratified_split
from bipa_g2p_byt5.model import load_model, load_tokenizer
from bipa_g2p_byt5.evaluation import evaluate_all_dialects, evaluate_with_min_per_batch


def main():
    parser = argparse.ArgumentParser(description="Avaliar modelo G2P ByT5")
    parser.add_argument("--model_dir", type=str, required=True, help="Caminho do modelo treinado.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--test_csv", type=str, default=None, help="CSV de teste (opcional).")
    parser.add_argument("--batch_size", type=int, default=96)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed_deterministic(cfg.get("seed", 42))

    tokenizer = load_tokenizer(args.model_dir)
    model = load_model(args.model_dir)
    model.eval()

    max_out = cfg.get("max_output_length", MAX_OUTPUT_LENGTH)

    dataset_path = cfg["dataset_path"]
    df = load_dataset(dataset_path)
    df = clean_dataset(df)
    phonema_lookup = build_phonema_lookup(df)

    if args.test_csv:
        test = pd.read_csv(args.test_csv, sep=";")
    else:
        _, _, test = stratified_split(df, seed=cfg.get("seed", 42))

    print(f"Avaliando {len(test)} exemplos de teste...\n")

    print("Resultados globais:")
    results, _, _, _ = evaluate_with_min_per_batch(
        test, df, model, tokenizer,
        phonema_lookup=phonema_lookup,
        max_out=max_out,
        batch_size=args.batch_size,
    )
    print(f"  PER Min: {results['PER_min']:.4f}")
    print(f"  PER Std: {results['PER_standard']:.4f}")
    print(f"  Exemplos: {results['num_examples']}")
    print(f"  Perfeitos: {results['num_perfect']}")

    print("\nResultados por dialeto:")
    evaluate_all_dialects(
        test, df, model, tokenizer,
        phonema_lookup=phonema_lookup,
        max_out=max_out,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
