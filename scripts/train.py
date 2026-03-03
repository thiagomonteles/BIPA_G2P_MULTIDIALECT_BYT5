"""Script de treinamento do modelo G2P multidialetal ByT5."""

import argparse
import os

import wandb
import yaml

from bipa_g2p_byt5.config import SEED, MAX_INPUT_LENGTH, MAX_OUTPUT_LENGTH
from bipa_g2p_byt5.utils import set_seed_deterministic
from bipa_g2p_byt5.data import (
    load_dataset,
    clean_dataset,
    build_phonema_lookup,
    stratified_split,
    create_hf_datasets,
    tokenize_datasets,
)
from bipa_g2p_byt5.model import load_model, load_tokenizer
from bipa_g2p_byt5.training import (
    PERMinEvaluationCallback,
    create_training_args,
    create_trainer,
)


def main():
    parser = argparse.ArgumentParser(description="Treinar modelo G2P ByT5 multidialetal")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Caminho para arquivo de configuracao YAML."
    )
    parser.add_argument("--dataset", type=str, default=None, help="Caminho para o TSV do BIPA.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", SEED)
    set_seed_deterministic(seed)

    wandb_key = os.environ.get("WANDB_API_KEY", "")
    if wandb_key:
        wandb.login(key=wandb_key)
    os.environ["WANDB_PROJECT"] = cfg.get("wandb_project", "bipa-g2p-byt5")
    os.environ["WANDB_WATCH"] = "false"

    dataset_path = args.dataset or cfg["dataset_path"]
    print(f"Carregando dataset de: {dataset_path}")
    df = load_dataset(dataset_path)
    df = clean_dataset(df)
    phonema_lookup = build_phonema_lookup(df)

    print("Realizando split estratificado...")
    train, dev, test = stratified_split(df, seed=seed)
    print(f"Train: {len(train)} | Dev: {len(dev)} | Test: {len(test)}")

    train.to_csv("data/processed/train_bipa_g2p.csv", index=False, sep=";")
    dev.to_csv("data/processed/dev_bipa_g2p.csv", index=False, sep=";")
    test.to_csv("data/processed/test_bipa_g2p.csv", index=False, sep=";")

    ds = create_hf_datasets(train, dev, test)

    model_name = cfg.get("model_name", "google/byt5-small")
    tokenizer = load_tokenizer(model_name)
    model = load_model(model_name)
    model.train()

    max_in = cfg.get("max_input_length", MAX_INPUT_LENGTH)
    max_out = cfg.get("max_output_length", MAX_OUTPUT_LENGTH)
    ds_tok = tokenize_datasets(ds, tokenizer, max_in, max_out)

    per_min_callback = PERMinEvaluationCallback(
        eval_df=dev,
        full_df=df,
        tokenizer=tokenizer,
        max_out=max_out,
        phonema_lookup=phonema_lookup,
        sample_size=cfg.get("eval_sample_size", 2000),
    )

    training_args = create_training_args(
        output_dir=cfg.get("output_dir", "output"),
        num_epochs=cfg.get("num_epochs", 10),
        learning_rate=cfg.get("learning_rate", 1.5e-4),
        batch_size=cfg.get("batch_size", 96),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 2),
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        weight_decay=cfg.get("weight_decay", 0.05),
        label_smoothing=cfg.get("label_smoothing", 0.1),
        seed=seed,
        run_name=cfg.get("run_name", "byt5-small-g2p-multidialetos"),
        report_to=cfg.get("report_to", "wandb"),
    )

    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        ds_tok=ds_tok,
        callbacks=[per_min_callback],
    )

    print("Iniciando treinamento...")
    trainer.train()
    print("Treinamento concluido.")

    save_dir = cfg.get("save_dir", "models/bipa-g2p-byt5-final")
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Modelo salvo em: {save_dir}")


if __name__ == "__main__":
    main()
