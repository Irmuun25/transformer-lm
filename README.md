# Transformer Language Model & Letter Counting Classifier

A PyTorch implementation of Transformer models for character-level language modeling and sequence classification.

**Author**: Munkh-Irmuun Munkhbat · [GitHub](https://github.com/Irmuun25) · [LinkedIn](https://linkedin.com/in/munkh-irmuun-munkhbat)

## Overview
This repository tackles two NLP tasks:

1. **Letter Counting (sequence classification):** For each character in a 20-character sequence, predict whether it has appeared 0, 1, or 2+ times before. This uses a Transformer layer written from scratch: scaled dot-product self-attention, residual connections, a feedforward block, and positional encodings.
2. **Neural Language Modeling:** Predict the next character with a causal-masked Transformer encoder trained on the `text8` Wikipedia dataset.

## Results
| Task | Metric | Result |
|---|---|---|
| Letter counting | Accuracy | 99.5% (about 80 seconds of training) |
| Language modeling | Dev perplexity | 5.39 (trained on 100K characters) |

## Repository Structure
* `transformer.py`: The from-scratch `TransformerLayer`, `PositionalEncoding`, and the sequence classification `Transformer` model.
* `transformer_lm.py`: The `NeuralLanguageModelModule` with causal masking, plus the language model training loop.
* `lm.py`: Entry point for language modeling. Includes a uniform baseline and evaluation (perplexity, average log probability, and normalization checks).
* `letter_counting.py`: Entry point for the letter counting task.
* `utils.py`: Helpers, including an `Indexer` for vocabulary mapping and a `Beam` class for keeping the top-n elements.

## Installation
```bash
git clone https://github.com/Irmuun25/transformer-lm.git
cd transformer-lm
pip install -r requirements.txt
```

The scripts expect the datasets in a `data/` folder, which is not tracked in Git.

## Usage

### Language model
Trains on `text8`, runs sanity checks, and reports perplexity:
```bash
python lm.py --model NEURAL --train_path data/text8-100k.txt --dev_path data/text8-dev.txt
```

### Letter counting
Trains the classifier on the `BEFORE` task (counting only previous occurrences) by default, prints predictions, and can plot attention maps for the validation set:
```bash
python letter_counting.py --task BEFORE --train data/lettercounting-train.txt --dev data/lettercounting-dev.txt
```
