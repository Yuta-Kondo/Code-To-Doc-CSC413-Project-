"""
Evaluation script - loads trained model and computes BLEU score + generates examples
"""

import torch
from tokenizers import Tokenizer
from datasets import load_dataset
from train import CodeToDocModel, generate, generate_greedy, compute_bleu_score, filter_dataset

# Configuration
D_MODEL = 256
N_LAYERS = 4
N_HEADS = 8
D_FF = 1024
MAX_SEQ_LEN = 512
DROPOUT = 0.1
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")
print("="*80)
print("Loading trained model and tokenizer...")
print("="*80)

# Load checkpoint first to get vocab size
checkpoint = torch.load("checkpoints/best_model.pt", map_location=DEVICE)
VOCAB_SIZE = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
print(f"Checkpoint loaded (vocab size from model: {VOCAB_SIZE})")

# Load tokenizer
tokenizer = Tokenizer.from_file("tokenizer.json")
print(f"Tokenizer loaded (vocab size: {tokenizer.get_vocab_size()})")

# Load model with correct vocab size
model = CodeToDocModel(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    n_layers=N_LAYERS,
    n_heads=N_HEADS,
    d_ff=D_FF,
    max_seq_len=MAX_SEQ_LEN,
    dropout=DROPOUT
).to(DEVICE)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Model loaded from epoch {checkpoint['epoch']}")
print(f"  Validation Loss: {checkpoint['val_loss']:.4f}")
print(f"  Validation Perplexity: {checkpoint['val_perplexity']:.2f}")

# Load test dataset
print("\n" + "="*80)
print("Loading test dataset...")
print("="*80)
dataset = load_dataset("claudios/code_search_net", "python")
test_data = dataset['test']
test_data_filtered = filter_dataset(test_data, tokenizer)
print(f"Test dataset loaded: {len(test_data_filtered)} examples")

# Compute BLEU score
print("\n" + "="*80)
print("Computing BLEU Score...")
print("="*80)
bleu_score = compute_bleu_score(model, tokenizer, test_data_filtered, DEVICE, num_samples=100)
print(f"\nBLEU Score: {bleu_score:.4f}")

# Generate examples
print("\n" + "="*80)
print("Generating Example Docstrings...")
print("="*80)

test_example = test_data_filtered[42]
test_code = test_example['func_code_string']
test_reference = test_example['func_documentation_string']

print("\n" + "-"*80)
print("INPUT CODE:")
print("-"*80)
print(test_code)

print("\n" + "-"*80)
print("REFERENCE DOCSTRING:")
print("-"*80)
print(test_reference)

print("\n" + "-"*80)
print("GENERATED DOCSTRING (Greedy):")
print("-"*80)
generated_greedy = generate_greedy(model, tokenizer, test_code, max_new_tokens=100, device=DEVICE)
print(generated_greedy)

print("\n" + "-"*80)
print("GENERATED DOCSTRING (Nucleus Sampling, top-p=0.9):")
print("-"*80)
generated_nucleus = generate(model, tokenizer, test_code, max_new_tokens=100, top_p=0.9, device=DEVICE)
print(generated_nucleus)

print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
print(f"BLEU Score: {bleu_score:.4f}")
print(f"Model from Epoch: {checkpoint['epoch']}")
print(f"Validation Perplexity: {checkpoint['val_perplexity']:.2f}")
