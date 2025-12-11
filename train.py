"""
CodeToDoc: Custom Decoder-Only Transformer for Code Documentation Generation
Built from scratch using PyTorch - No high-level transformer wrappers used.
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tqdm import tqdm
from typing import Optional
from torchmetrics.text import BLEUScore
import re


# HELPER: Remove Docstrings (Prevent Data Leakage)
def remove_docstring(code):
    """Remove docstring from code to prevent data leakage"""
    # Match Python docstrings (triple quotes, must be first statement in function)
    pattern = r'(def\s+\w+\s*\([^)]*\)\s*:\s*)("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'
    cleaned = re.sub(pattern, r'\1', code)
    return cleaned


def train_tokenizer(dataset, vocab_size=30000, save_path="tokenizer.json"):
    """
    Train a BPE tokenizer on the code and docstring corpus.

    Args:
        dataset: Hugging Face dataset with 'func_code_string' and 'func_documentation_string'
        vocab_size: Target vocabulary size
        save_path: Path to save the trained tokenizer
    """
    print("Training BPE tokenizer...")

    # Initialize tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    # Define trainer
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[START]", "[SEP]", "[END]"],
        show_progress=True
    )

    # Create iterator over text data
    def batch_iterator(batch_size=1000):
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]
            texts = []
            for code, doc in zip(batch['func_code_string'], batch['func_documentation_string']):
                if code and doc:  # Skip None values
                    texts.append(code)
                    texts.append(doc)
            yield texts

    # Train tokenizer
    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    # Add post-processor for special tokens
    tokenizer.post_processor = TemplateProcessing(
        single="[START] $A [END]",
        special_tokens=[
            ("[START]", tokenizer.token_to_id("[START]")),
            ("[END]", tokenizer.token_to_id("[END]")),
        ],
    )

    # Save tokenizer
    tokenizer.save(save_path)
    print(f"Tokenizer trained and saved to {save_path}")

    return tokenizer


class CodeToDocDataset(Dataset):
    """
    Dataset for code-to-documentation generation.
    Formats: [START] code_tokens [SEP] docstring_tokens [END]
    """

    def __init__(self, data, tokenizer, max_seq_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # Get special token IDs
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.start_id = tokenizer.token_to_id("[START]")
        self.sep_id = tokenizer.token_to_id("[SEP]")
        self.end_id = tokenizer.token_to_id("[END]")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        code = item['func_code_string']
        doc = item['func_documentation_string']

        # Remove docstring from code to prevent data leakage
        code = remove_docstring(code)

        # Tokenize code and docstring separately
        code_tokens = self.tokenizer.encode(code).ids
        doc_tokens = self.tokenizer.encode(doc).ids

        # Format: [START] code_tokens [SEP] doc_tokens [END]
        # Note: tokenizer already adds [START] and [END], so we remove them first
        # and reconstruct manually
        code_tokens = code_tokens[1:-1] if len(code_tokens) > 2 else code_tokens
        doc_tokens = doc_tokens[1:-1] if len(doc_tokens) > 2 else doc_tokens

        # Construct sequence
        sequence = [self.start_id] + code_tokens + [self.sep_id] + doc_tokens + [self.end_id]

        # Truncate if necessary
        if len(sequence) > self.max_seq_len:
            # Keep [START], truncate code/doc proportionally, keep [END]
            available_len = self.max_seq_len - 3  # -3 for [START], [SEP], [END]
            code_len = len(code_tokens)
            doc_len = len(doc_tokens)

            if code_len + doc_len > available_len:
                # Truncate code and doc proportionally
                code_ratio = code_len / (code_len + doc_len)
                new_code_len = int(available_len * code_ratio)
                new_doc_len = available_len - new_code_len

                code_tokens = code_tokens[:new_code_len]
                doc_tokens = doc_tokens[:new_doc_len]

                sequence = [self.start_id] + code_tokens + [self.sep_id] + doc_tokens + [self.end_id]

        # Create input (all tokens except last) and target (all tokens except first)
        input_ids = sequence[:-1]
        target_ids = sequence[1:]

        # Create loss mask: 1 for docstring tokens, 0 for code tokens
        # We want to calculate loss only on the docstring part
        sep_pos = input_ids.index(self.sep_id) if self.sep_id in input_ids else len(input_ids)
        loss_mask = [0] * (sep_pos + 1) + [1] * (len(input_ids) - sep_pos - 1)

        # Pad sequences
        seq_len = len(input_ids)
        padding_len = self.max_seq_len - 1 - seq_len  # -1 because we removed last token

        input_ids = input_ids + [self.pad_id] * padding_len
        target_ids = target_ids + [self.pad_id] * padding_len
        loss_mask = loss_mask + [0] * padding_len

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'target_ids': torch.tensor(target_ids, dtype=torch.long),
            'loss_mask': torch.tensor(loss_mask, dtype=torch.float),
        }


def filter_dataset(dataset, tokenizer, min_code_len=10, max_code_len=512,
                   min_doc_len=5, max_doc_len=100):
    """
    Filter dataset based on token length constraints.
    """
    print(f"Filtering dataset (original size: {len(dataset)})...")

    def is_valid(example):
        code = example['func_code_string']
        doc = example['func_documentation_string']

        if not code or not doc:
            return False

        # Tokenize and check lengths
        code_tokens = tokenizer.encode(code).ids
        doc_tokens = tokenizer.encode(doc).ids

        code_len = len(code_tokens)
        doc_len = len(doc_tokens)

        return (min_code_len <= code_len <= max_code_len and
                min_doc_len <= doc_len <= max_doc_len)

    filtered = dataset.filter(is_valid)
    print(f"Filtered dataset size: {len(filtered)}")

    return filtered


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for transformer models.
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix [max_seq_len, d_model]
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # [max_seq_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            (-math.log(10000.0) / d_model))  # [d_model/2]

        pe[:, 0::2] = torch.sin(position * div_term)  # Even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices

        # Register as buffer (not a parameter, but should be saved with model)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_seq_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [Batch, Seq_Len, d_model]
        Returns:
            [Batch, Seq_Len, d_model]
        """
        # Add positional encoding
        x = x + self.pe[:, :x.size(1), :]  # [Batch, Seq_Len, d_model]
        return self.dropout(x)


class SwiGLU(nn.Module):
    """
    SwiGLU activation function: SwiGLU(x) = Swish(xW) * (xV) @ W2
    Reference: "GLU Variants Improve Transformer" (Shazeer, 2020)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w = nn.Linear(d_model, d_ff, bias=False)
        self.v = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.swish = nn.SiLU()  # Swish activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [Batch, Seq_Len, d_model]
        Returns:
            [Batch, Seq_Len, d_model]
        """
        # SwiGLU(x) = Swish(xW) ⊙ (xV) @ W2
        swish_gate = self.swish(self.w(x))  # [Batch, Seq_Len, d_ff]
        x_v = self.v(x)  # [Batch, Seq_Len, d_ff]
        x = swish_gate * x_v  # [Batch, Seq_Len, d_ff]
        x = self.w2(x)  # [Batch, Seq_Len, d_model]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    Masked Multi-Head Self-Attention with causal masking.
    Implements attention manually without using nn.MultiheadAttention.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Dimension per head

        # Linear projections for Q, K, V
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # Causal mask (upper triangular matrix of -inf)
        # Will be created dynamically based on sequence length

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [Batch, Seq_Len, d_model]
            mask: Optional [Seq_Len, Seq_Len] causal mask
        Returns:
            [Batch, Seq_Len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # Linear projections and reshape to [Batch, n_heads, Seq_Len, d_k]
        q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # q, k, v: [Batch, n_heads, Seq_Len, d_k]

        # Scaled dot-product attention
        # scores = Q @ K^T / sqrt(d_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores: [Batch, n_heads, Seq_Len, Seq_Len]

        # Apply causal mask (prevent attending to future tokens)
        if mask is None:
            # Create causal mask: upper triangular matrix of -inf
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()

        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        # scores: [Batch, n_heads, Seq_Len, Seq_Len]

        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)  # [Batch, n_heads, Seq_Len, Seq_Len]
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)  # [Batch, n_heads, Seq_Len, d_k]

        # Concatenate heads and apply output projection
        attn_output = attn_output.transpose(1, 2).contiguous()  # [Batch, Seq_Len, n_heads, d_k]
        attn_output = attn_output.view(batch_size, seq_len, d_model)  # [Batch, Seq_Len, d_model]

        output = self.w_o(attn_output)  # [Batch, Seq_Len, d_model]

        return output


class TransformerDecoderBlock(nn.Module):
    """
    Single Transformer Decoder Block with Pre-Norm architecture.
    Architecture: x = x + Sublayer(LayerNorm(x))
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Pre-norm layer norms
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # Sub-layers
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = SwiGLU(d_model, d_ff, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [Batch, Seq_Len, d_model]
            mask: Optional causal mask
        Returns:
            [Batch, Seq_Len, d_model]
        """
        # Pre-norm: x = x + SelfAttention(LayerNorm(x))
        x = x + self.attention(self.ln1(x), mask)  # [Batch, Seq_Len, d_model]

        # Pre-norm: x = x + FFN(LayerNorm(x))
        x = x + self.feed_forward(self.ln2(x))  # [Batch, Seq_Len, d_model]

        return x


class CodeToDocModel(nn.Module):
    """
    Decoder-Only Transformer for Code-to-Documentation Generation (GPT-style).
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)

        # Transformer decoder blocks
        self.decoder_blocks = nn.ModuleList([
            TransformerDecoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Final layer norm (pre-norm architecture applies LN before final projection)
        self.ln_f = nn.LayerNorm(d_model)

        # Output projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights between embedding and output projection (optional but common)
        self.lm_head.weight = self.token_embedding.weight

        # Initialize parameters
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using Xavier/Glorot initialization."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids: [Batch, Seq_Len]
            mask: Optional causal mask [Seq_Len, Seq_Len]
        Returns:
            logits: [Batch, Seq_Len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        x = self.token_embedding(input_ids)  # [Batch, Seq_Len, d_model]

        # Add positional encoding
        x = self.pos_encoding(x)  # [Batch, Seq_Len, d_model]

        # Pass through decoder blocks
        for block in self.decoder_blocks:
            x = block(x, mask)  # [Batch, Seq_Len, d_model]

        # Final layer norm
        x = self.ln_f(x)  # [Batch, Seq_Len, d_model]

        # Project to vocabulary
        logits = self.lm_head(x)  # [Batch, Seq_Len, vocab_size]

        return logits


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1
):
    """
    Create a learning rate scheduler with linear warmup and cosine decay.

    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        min_lr_ratio: Minimum learning rate as a ratio of max lr
    """
    def lr_lambda(current_step: int):
        # Warmup phase
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        # Cosine decay phase
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

        # Scale to min_lr_ratio
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)


def compute_loss(logits, targets, loss_mask):
    """
    Compute masked cross-entropy loss.

    Args:
        logits: [Batch, Seq_Len, vocab_size]
        targets: [Batch, Seq_Len]
        loss_mask: [Batch, Seq_Len] - 1 for positions to include in loss, 0 to ignore
    Returns:
        loss: Scalar tensor
    """
    batch_size, seq_len, vocab_size = logits.shape

    # Reshape for cross entropy
    logits_flat = logits.view(-1, vocab_size)  # [Batch * Seq_Len, vocab_size]
    targets_flat = targets.view(-1)  # [Batch * Seq_Len]

    # Compute loss without reduction
    loss = F.cross_entropy(logits_flat, targets_flat, reduction='none')  # [Batch * Seq_Len]

    # Apply mask
    loss = loss.view(batch_size, seq_len)  # [Batch, Seq_Len]
    loss = loss * loss_mask  # [Batch, Seq_Len]

    # Average over non-masked positions
    loss = loss.sum() / loss_mask.sum()

    return loss


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)  # [Batch, Seq_Len]
        target_ids = batch['target_ids'].to(device)  # [Batch, Seq_Len]
        loss_mask = batch['loss_mask'].to(device)  # [Batch, Seq_Len]

        # Forward pass
        logits = model(input_ids)  # [Batch, Seq_Len, vocab_size]

        # Compute loss
        loss = compute_loss(logits, target_ids, loss_mask)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Update weights
        optimizer.step()
        scheduler.step()

        # Update metrics
        total_loss += loss.item()
        avg_loss = total_loss / (batch_idx + 1)

        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{avg_loss:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.6f}'
        })

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            loss_mask = batch['loss_mask'].to(device)

            # Forward pass
            logits = model(input_ids)

            # Compute loss
            loss = compute_loss(logits, target_ids, loss_mask)
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)

    return avg_loss, perplexity


# 6. INFERENCE & GENERATION
@torch.no_grad()
def generate(
    model,
    tokenizer,
    code_string: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: float = 0.9,
    device: str = 'cuda'
):
    """
    Generate docstring for given code using nucleus sampling (top-p).

    Args:
        model: Trained CodeToDocModel
        tokenizer: Trained tokenizer
        code_string: Python code as string
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling probability threshold
        device: Device to run on
    Returns:
        generated_docstring: Generated documentation string
    """
    model.eval()

    # Remove docstring from code to prevent data leakage
    code_string = remove_docstring(code_string)

    # Tokenize code
    code_tokens = tokenizer.encode(code_string).ids
    code_tokens = code_tokens[1:-1] if len(code_tokens) > 2 else code_tokens  # Remove [START] and [END]

    # Create initial sequence: [START] code_tokens [SEP]
    start_id = tokenizer.token_to_id("[START]")
    sep_id = tokenizer.token_to_id("[SEP]")
    end_id = tokenizer.token_to_id("[END]")

    sequence = [start_id] + code_tokens + [sep_id]
    input_ids = torch.tensor([sequence], dtype=torch.long, device=device)  # [1, Seq_Len]

    # Generate tokens autoregressively
    generated_tokens = []

    for _ in range(max_new_tokens):
        # Forward pass
        logits = model(input_ids)  # [1, Seq_Len, vocab_size]

        # Get logits for the last token
        next_token_logits = logits[0, -1, :] / temperature  # [vocab_size]

        # Apply nucleus sampling (top-p)
        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep at least one token
        sorted_indices_to_remove[0] = False

        # Scatter back to original indices
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        next_token_logits[indices_to_remove] = float('-inf')

        # Sample from the filtered distribution
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # [1]

        # Check for end token
        if next_token.item() == end_id:
            break

        generated_tokens.append(next_token.item())

        # Append to sequence
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)  # [1, Seq_Len + 1]

    # Decode generated tokens
    generated_text = tokenizer.decode(generated_tokens)

    return generated_text


def generate_greedy(
    model,
    tokenizer,
    code_string: str,
    max_new_tokens: int = 100,
    device: str = 'cuda'
):
    """
    Generate docstring using greedy decoding.
    """
    model.eval()

    # Tokenize code
    code_tokens = tokenizer.encode(code_string).ids
    code_tokens = code_tokens[1:-1] if len(code_tokens) > 2 else code_tokens

    # Create initial sequence
    start_id = tokenizer.token_to_id("[START]")
    sep_id = tokenizer.token_to_id("[SEP]")
    end_id = tokenizer.token_to_id("[END]")

    sequence = [start_id] + code_tokens + [sep_id]
    input_ids = torch.tensor([sequence], dtype=torch.long, device=device)

    generated_tokens = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids)
            next_token_logits = logits[0, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)

            if next_token.item() == end_id:
                break

            generated_tokens.append(next_token.item())
            input_ids = torch.cat([input_ids, next_token.view(1, 1)], dim=1)

    return tokenizer.decode(generated_tokens)


def compute_bleu_score(model, tokenizer, test_dataset, device, num_samples=100):
    """
    Compute BLEU score on test set.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        test_dataset: Test dataset (raw data, not DataLoader)
        device: Device
        num_samples: Number of samples to evaluate
    Returns:
        bleu_score: BLEU score
    """
    bleu = BLEUScore()

    num_samples = min(num_samples, len(test_dataset))
    predictions = []
    references = []

    print(f"\nComputing BLEU score on {num_samples} samples...")

    for i in tqdm(range(num_samples)):
        example = test_dataset[i]
        code = example['func_code_string']
        reference_doc = example['func_documentation_string']

        # Generate prediction
        predicted_doc = generate_greedy(model, tokenizer, code, max_new_tokens=100, device=device)

        predictions.append(predicted_doc)
        references.append([reference_doc])  # BLEU expects list of references

    # Compute BLEU
    bleu_score = bleu(predictions, references)

    return bleu_score.item()


def main():
    # Hyperparameters
    VOCAB_SIZE = 30000  # Restored to original (large dataset)
    D_MODEL = 256
    N_LAYERS = 4
    N_HEADS = 8
    D_FF = 1024
    MAX_SEQ_LEN = 512
    DROPOUT = 0.1

    BATCH_SIZE = 32  # Restored to original
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 0.1
    WARMUP_STEPS = 1000  # Restored to original
    NUM_EPOCHS = 10

    if torch.cuda.is_available():
        DEVICE = 'cuda'
    elif torch.backends.mps.is_available():
        DEVICE = 'mps'
    else:
        DEVICE = 'cpu'
    print(f"Using device: {DEVICE}")

    # Create output directory
    os.makedirs("checkpoints", exist_ok=True)

    # Step 1: Load Dataset
    print("\n" + "="*80)
    print("STEP 1: Loading CodeSearchNet Dataset...")
    print("="*80)

    # Use the Parquet version of CodeSearchNet (no deprecated loading scripts)
    # Source: https://huggingface.co/datasets/claudios/code_search_net
    print("Loading CodeSearchNet dataset (Python subset)...")
    print("Using Parquet format (fast loading, no deprecated scripts)...")

    dataset = load_dataset("claudios/code_search_net", "python")

    # Get train/val/test splits - already has correct field names!
    # Fields: func_code_string, func_documentation_string (exactly what we need)
    train_data = dataset['train']
    val_data = dataset['validation']
    test_data = dataset['test']

    print(f"Train size: {len(train_data)}")
    print(f"Validation size: {len(val_data)}")
    print(f"Test size: {len(test_data)}")

    # Step 2: Train Tokenizer
    print("\n" + "="*80)
    print("STEP 2: Training BPE Tokenizer...")
    print("="*80)

    tokenizer_path = "tokenizer.json"

    if os.path.exists(tokenizer_path):
        print(f"Loading existing tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        # Use a subset for faster tokenizer training (dataset is large)
        print(f"Training tokenizer on subset of training data...")
        tokenizer_train_data = train_data.select(range(min(50000, len(train_data))))
        tokenizer = train_tokenizer(tokenizer_train_data, vocab_size=VOCAB_SIZE, save_path=tokenizer_path)

    print(f"Tokenizer vocabulary size: {tokenizer.get_vocab_size()}")

    # Step 3: Filter Dataset
    print("\n" + "="*80)
    print("STEP 3: Filtering Dataset...")
    print("="*80)

    train_data_filtered = filter_dataset(train_data, tokenizer)
    val_data_filtered = filter_dataset(val_data, tokenizer)
    test_data_filtered = filter_dataset(test_data, tokenizer)

    # Step 4: Create DataLoaders
    print("\n" + "="*80)
    print("STEP 4: Creating DataLoaders...")
    print("="*80)

    train_dataset = CodeToDocDataset(train_data_filtered, tokenizer, MAX_SEQ_LEN)
    val_dataset = CodeToDocDataset(val_data_filtered, tokenizer, MAX_SEQ_LEN)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True if DEVICE == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True if DEVICE == 'cuda' else False
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    # Step 5: Initialize Model
    print("\n" + "="*80)
    print("STEP 5: Initializing Model...")
    print("="*80)

    model = CodeToDocModel(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        d_ff=D_FF,
        max_seq_len=MAX_SEQ_LEN,
        dropout=DROPOUT
    ).to(DEVICE)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Step 6: Setup Optimizer and Scheduler
    print("\n" + "="*80)
    print("STEP 6: Setting up Optimizer and Scheduler...")
    print("="*80)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY
    )

    num_training_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=num_training_steps,
        min_lr_ratio=0.1
    )

    print(f"Total training steps: {num_training_steps}")
    print(f"Warmup steps: {WARMUP_STEPS}")

    # Step 7: Training Loop
    print("\n" + "="*80)
    print("STEP 7: Training Model...")
    print("="*80)

    best_val_loss = float('inf')
    training_history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'='*80}")

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE, epoch)

        # Evaluate
        val_loss, val_perplexity = evaluate(model, val_loader, DEVICE)

        # Log results
        print(f"\nEpoch {epoch} Results:")
        print(f"  Training Loss: {train_loss:.4f}")
        print(f"  Validation Loss: {val_loss:.4f}")
        print(f"  Validation Perplexity: {val_perplexity:.2f}")

        training_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_perplexity': val_perplexity
        })

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = "checkpoints/best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_perplexity': val_perplexity,
            }, checkpoint_path)
            print(f"  ✓ Saved best model to {checkpoint_path}")

    # Step 8: Evaluation on Test Set
    print("\n" + "="*80)
    print("STEP 8: Final Evaluation...")
    print("="*80)

    # Load best model
    checkpoint = torch.load("checkpoints/best_model.pt")
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")

    # Compute BLEU score
    bleu_score = compute_bleu_score(model, tokenizer, test_data_filtered, DEVICE, num_samples=100)
    print(f"\nBLEU Score on Test Set: {bleu_score:.4f}")

    # Step 9: Qualitative Test
    print("\n" + "="*80)
    print("STEP 9: Qualitative Test - Generating Example Docstring")
    print("="*80)

    # Get a random test example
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
    print("TRAINING COMPLETE!")
    print("="*80)
    print("\nTraining History:")
    for record in training_history:
        print(f"Epoch {record['epoch']}: "
              f"Train Loss={record['train_loss']:.4f}, "
              f"Val Loss={record['val_loss']:.4f}, "
              f"Val Perplexity={record['val_perplexity']:.2f}")

    print(f"\nBest Validation Loss: {best_val_loss:.4f}")
    print(f"Test BLEU Score: {bleu_score:.4f}")
    print(f"\nModel and tokenizer saved to:")
    print(f"  - checkpoints/best_model.pt")
    print(f"  - tokenizer.json")


if __name__ == "__main__":
    main()
