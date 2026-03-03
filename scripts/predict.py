"""Script de inferencia: converte grafemas em fonemas IPA."""

import argparse
import sys

from bipa_g2p_byt5.config import MAX_OUTPUT_LENGTH
from bipa_g2p_byt5.model import load_model, load_tokenizer, predict
from bipa_g2p_byt5.utils import tag_dialeto


def main():
    parser = argparse.ArgumentParser(description="Inferencia G2P: palavra -> IPA")
    parser.add_argument("--model_dir", type=str, required=True, help="Caminho do modelo treinado.")
    parser.add_argument("--palavra", type=str, required=True, help="Palavra a ser transcrita.")
    parser.add_argument(
        "--dialeto",
        type=str,
        default="brasil",
        help="Dialeto (ex: brasil, são paulo, rio de janeiro, regiao sul, regiao nordeste, regiao centro oeste).",
    )
    parser.add_argument("--num_beams", type=int, default=6)
    parser.add_argument("--max_length", type=int, default=MAX_OUTPUT_LENGTH)
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model_dir)
    model = load_model(args.model_dir)
    model.eval()

    dialeto_tag = tag_dialeto(args.dialeto)
    input_text = f"{dialeto_tag} {args.palavra.strip().lower()}"

    result = predict(
        input_text,
        model,
        tokenizer,
        max_length=args.max_length,
        num_beams=args.num_beams,
    )

    print(f"Entrada:  {input_text}")
    print(f"Fonemas:  {result}")


if __name__ == "__main__":
    main()
