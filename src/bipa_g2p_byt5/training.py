"""Treinamento: metricas, callback PER minimo, criacao do Trainer."""

import math
import time

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)

from .config import SEED, MAX_INPUT_LENGTH, MAX_OUTPUT_LENGTH
from .utils import tag_dialeto


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def per_list(pred: str, ref: str) -> float:
    """Calcula PER entre predicao e uma unica referencia."""
    p, r = pred.strip().split(), ref.strip().split()
    if not r:
        return 0.0 if not p else 1.0
    return Levenshtein.distance(p, r) / len(r)


def per_min(pred: str, refs: list[str] | str) -> float:
    """Calcula PER MINIMO considerando multiplas variacoes.

    Retorna o menor PER entre todas as referencias validas.
    """
    if isinstance(refs, str):
        refs = [refs]
    if not refs:
        return 1.0
    return min(per_list(pred, ref) for ref in refs)


def _safe_batch_decode(sequences, tokenizer):
    """Decodificacao segura para ByT5."""
    arr = np.asarray(sequences)
    offset = getattr(tokenizer, "offset", 3)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    cleaned = []
    for row in arr:
        cleaned_row = []
        for x in row:
            xi = int(x)
            if xi in special_ids:
                cleaned_row.append(xi)
            else:
                u = xi - offset
                if 0 <= u <= 0x10FFFF:
                    cleaned_row.append(xi)
        cleaned.append(cleaned_row)
    return tokenizer.batch_decode(cleaned, skip_special_tokens=True)


def make_compute_metrics(tokenizer):
    """Retorna funcao compute_metrics vinculada ao tokenizer."""

    def compute_metrics(eval_pred):
        pred_ids, label_ids = eval_pred
        preds = _safe_batch_decode(pred_ids, tokenizer)
        labels = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)
        refs = _safe_batch_decode(labels, tokenizer)
        return {"PER": float(np.mean([per_list(p, r) for p, r in zip(preds, refs)]))}

    return compute_metrics


# ---------------------------------------------------------------------------
# Callback PER Minimo
# ---------------------------------------------------------------------------

class PERMinEvaluationCallback(TrainerCallback):
    """Callback que calcula PER MINIMO durante a validacao em cada epoca.

    Considera todas as variacoes foneticas validas para cada palavra.
    """

    def __init__(self, eval_df, full_df, tokenizer, max_out, phonema_lookup, sample_size=None):
        self.eval_df = eval_df
        self.full_df = full_df
        self.tokenizer = tokenizer
        self.max_out = max_out
        self.phonema_lookup = phonema_lookup
        self.sample_size = sample_size

        if sample_size and len(eval_df) > sample_size:
            self.eval_df_sample = eval_df.sample(n=sample_size, random_state=42)
        else:
            self.eval_df_sample = eval_df

    def on_evaluate(self, args, state, control, model, metrics=None, **kwargs):
        if metrics is None or "eval_loss" not in metrics:
            return

        start_time = time.time()

        try:
            from .evaluation import evaluate_with_min_per_batch

            results_min, _, _, _ = evaluate_with_min_per_batch(
                self.eval_df_sample,
                self.full_df,
                model,
                self.tokenizer,
                phonema_lookup=self.phonema_lookup,
                max_out=self.max_out,
                batch_size=args.per_device_eval_batch_size,
            )

            metrics["eval_PER_min"] = results_min["PER_min"]
            metrics["eval_PER_standard"] = results_min["PER_standard"]
            metrics["eval_accuracy"] = (
                results_min["num_perfect"] / results_min["num_examples"]
                if results_min["num_examples"] > 0
                else 0.0
            )
            metrics["eval_num_perfect"] = results_min["num_perfect"]

            improvement = results_min["PER_standard"] - results_min["PER_min"]
            metrics["eval_PER_improvement"] = improvement

            elapsed = time.time() - start_time
            print(
                f"PER Min: {results_min['PER_min']:.4f} | "
                f"PER Std: {results_min['PER_standard']:.4f} | "
                f"Acc: {metrics['eval_accuracy']:.2%} | "
                f"Tempo: {elapsed:.1f}s"
            )

        except Exception as e:
            print(f"Erro ao calcular PER minimo: {e}")


# ---------------------------------------------------------------------------
# Setup do Trainer
# ---------------------------------------------------------------------------

def create_training_args(
    output_dir: str = "output",
    num_epochs: int = 10,
    learning_rate: float = 1.5e-4,
    batch_size: int = 96,
    gradient_accumulation_steps: int = 2,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    seed: int = SEED,
    run_name: str = "byt5-small-g2p-multidialetos",
    report_to: str = "wandb",
) -> Seq2SeqTrainingArguments:
    """Cria Seq2SeqTrainingArguments com hiperparametros padrao."""
    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        seed=seed,
        data_seed=seed,
        full_determinism=True,
        logging_steps=100,
        save_total_limit=3,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        auto_find_batch_size=False,
        optim="adafactor",
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        label_smoothing_factor=label_smoothing,
        max_grad_norm=1.0,
        predict_with_generate=False,
        gradient_checkpointing=False,
        fp16=False,
        bf16=False,
        tf32=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=2,
        dataloader_persistent_workers=False,
        report_to=[report_to],
        run_name=run_name,
    )


def create_trainer(
    model,
    tokenizer,
    args: Seq2SeqTrainingArguments,
    ds_tok,
    callbacks=None,
) -> Seq2SeqTrainer:
    """Cria Seq2SeqTrainer configurado."""
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    model.config.use_cache = False

    return Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=None,
        callbacks=callbacks or [],
    )
