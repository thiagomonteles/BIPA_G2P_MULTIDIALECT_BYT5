# BIPA G2P ByT5

![BIPA ByT5 Architecture](Figs/BIPA_Byt5.png)

Multidialect Grapheme-to-Phoneme (G2P) model for Brazilian Portuguese, based on **ByT5-small** (byte-level T5).

The model takes a word plus a dialect tag and returns its phonemic transcription in IPA. It supports six Brazilian Portuguese dialectal variants derived from the BIPA dataset (Brazilian IPA phonetic base).

## Supported dialects

| Tag                    | Description          |
| ---------------------- | -------------------- |
| `brasil`               | General Brazilian    |
| `são paulo`            | São Paulo            |
| `rio de janeiro`       | Rio de Janeiro       |
| `regiao sul`           | Southern Brazil      |
| `regiao nordeste`      | Northeast Brazil     |
| `regiao centro oeste`  | Central-West Brazil  |

## Project structure

```
bipa-g2p-byt5/
├── src/bipa_g2p_byt5/        # Main Python package
│   ├── config.py             # Constants and configuration
│   ├── utils.py              # Seeds, IPA normalization, dialect tags
│   ├── data.py               # Loading, cleaning, splitting
│   ├── model.py              # Model loading and inference
│   ├── training.py           # Metrics, PER callback, Trainer
│   └── evaluation.py         # Evaluation by dialect
├── scripts/                  # CLI scripts
│   ├── train.py              # Training
│   ├── evaluate.py           # Evaluation
│   └── predict.py            # Inference
├── notebooks/                # Original reference notebook
├── configs/default.yaml      # Hyperparameters
├── data/                     # Data (not versioned)
├── models/                   # Checkpoints (not versioned)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

Place the BIPA TSV file in `data/raw/` and run:

```bash
cd bipa-g2p-byt5
python -m scripts.train --config configs/default.yaml
```

### Evaluation

```bash
python -m scripts.evaluate --model_dir models/bipa-g2p-byt5-final --config configs/default.yaml
```

### Inference

```bash
python -m scripts.predict --model_dir models/bipa-g2p-byt5-final --palavra "escândalo" --dialeto "rio de janeiro"
```

Expected output:
```
Entrada:  [rio-de-janeiro] escândalo
Fonemas:  isˈkɐ̃.da.lu
```

## Metrics

The model is evaluated with **PER (Phoneme Error Rate)** and **PER Min**, which considers all valid phonetic variants for each word in the original dataset.

## YAML configuration

All hyperparameters can be adjusted in `configs/default.yaml`. To use Weights & Biases, set the `WANDB_API_KEY` environment variable.

