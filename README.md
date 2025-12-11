# Code Documentation Generator

CSC413 project - transformer model for generating Python docstrings.

## What it does

Takes Python code as input and generates documentation strings. Built a decoder-only transformer from scratch (no nn.TransformerEncoder or anything like that).

## Model

- 12M parameters
- 4 layers, 8 attention heads
- 256 embedding dim
- SwiGLU activation
- BPE tokenizer (30k vocab)

## Data

CodeSearchNet Python dataset (~333k training examples). Filtered to keep reasonable lengths.

## Training

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py
```

Takes 3-4 hours on A100 GPU. Uses AdamW optimizer with cosine learning rate schedule.

## Evaluation

```bash
python evaluate.py
```

Gets BLEU score on test set and generates some examples.

## Results

- BLEU: 0.23
- Perplexity: 2.0

Not perfect but reasonable for the model size.

## Files

- train.py - model + training code
- evaluate.py - eval script
- requirements.txt - deps