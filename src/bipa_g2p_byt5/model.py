"""Carregamento do modelo e tokenizer ByT5."""

import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from .config import MODEL_NAME


def load_tokenizer(model_name_or_path: str = MODEL_NAME):
    """Carrega o tokenizer ByT5."""
    return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)


def load_model(model_name_or_path: str = MODEL_NAME, device: str | None = None):
    """Carrega o modelo ByT5 para Seq2Seq.

    Args:
        model_name_or_path: nome do HuggingFace Hub ou caminho local.
        device: 'cuda', 'cpu' ou None (auto).

    Returns:
        modelo em eval mode no device especificado.
    """
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name_or_path,
        use_safetensors=True,
        trust_remote_code=False,
    )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model


def predict(
    text: str,
    model,
    tokenizer,
    max_length: int = 35,
    num_beams: int = 6,
) -> str:
    """Faz a predicao G2P para uma unica entrada.

    Args:
        text: entrada formatada, ex: '[brasil] escandalo'.
        model: modelo treinado.
        tokenizer: tokenizer ByT5.
        max_length: comprimento maximo da saida.
        num_beams: numero de beams para beam search.

    Returns:
        transcricao fonetica predita.
    """
    model.eval()
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def predict_batch(
    texts: list[str],
    model,
    tokenizer,
    max_length: int = 35,
    num_beams: int = 6,
    batch_size: int = 96,
) -> list[str]:
    """Faz predicoes G2P em batch.

    Args:
        texts: lista de entradas formatadas.
        model: modelo treinado.
        tokenizer: tokenizer ByT5.
        max_length: comprimento maximo da saida.
        num_beams: numero de beams para beam search.
        batch_size: tamanho do batch.

    Returns:
        lista de transcricoes foneticas preditas.
    """
    model.eval()
    all_preds = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
            )

        preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        all_preds.extend(preds)

    return all_preds
