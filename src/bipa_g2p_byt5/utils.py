"""Funcoes utilitarias: seed, normalizacao IPA, tags de dialeto."""

import os
import re
import random

import numpy as np
import torch
from transformers import set_seed


def set_seed_deterministic(seed: int = 42) -> None:
    """Configura seeds e flags para reproducibilidade total."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def normalize_ipa(s: str) -> str:
    """Normaliza string IPA removendo espacos extras."""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def tag_dialeto(s: str) -> str:
    """Cria tag de dialeto para input do modelo. Ex: 'rio de janeiro' -> '[rio-de-janeiro]'."""
    s = re.sub(r"\s+", "-", s.strip().lower())
    return f"[{s}]"


def normalizar_fonema(fonema: str) -> str:
    """Remove marcas de prosodia e sinais suprassegmentais de uma string fonemica IPA."""
    prosodia_regex = (
        r"[ˈˌ.ːˑ˞ˠˤ˦˧˨˩˥˩˨˦˧˥˩˩ːˑ˙ˤˀˁ˂˃˄˅˔˕˖˗˘˙˚˛˜˝"
        r"\u02C8\u02CC\u2027\u02D0\u02D1\u203F\u0300-\u036F]"
    )
    return re.sub(prosodia_regex, "", fonema)
