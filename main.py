from datetime import datetime
import torch
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
import os
import math

from torch.utils.tensorboard import SummaryWriter
from model import AgentialBDHDiffAttn
from dataset import Dolma3Dataset

# Config
MODEL_N = 8192
MODEL_D = 384
MODEL_H = 4
MODEL_L = 9
BATCH_SIZE = 32
SEQ_LEN = 128
TOTAL_STEPS = 51001
VAL_INTERVAL = 1000
SAVE_INTERVAL = 1000

TOKENIZER_MODE = "custom" # "byte", "gpt2", or "custom"

if TOKENIZER_MODE == "gpt2":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    VOCAB_SIZE = tokenizer.vocab_size + 1 
elif TOKENIZER_MODE == "custom":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("./custom_tokenizer")
    VOCAB_SIZE = tokenizer.vocab_size # Should be 16k
else:
    VOCAB_SIZE = 256 # Byte-level


def get_lr(step, total_steps, warmup_steps=1000, max_lr=1e-3, min_lr=5e-5):
    # Cosine decay with warmup
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step > total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)

def main():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Tokenizer Mode: {TOKENIZER_MODE} | Vocab Size: {VOCAB_SIZE}")

    # Initialize Model
    model = AgentialBDHDiffAttn(n=MODEL_N, d=MODEL_D, h=MODEL_H, L=MODEL_L, max_seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE)

    for step in range(TOTAL_STEPS-1, 0, -SAVE_INTERVAL):
        if os.path.exists(f"checkpoint_step_{step}.pt"):
            checkpoint = torch.load(f"checkpoint_step_{step}.pt")
            # Load with strict=False to allow missing keys (e.g., wpe for old checkpoints)
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
            
            # Initialize any missing positional embeddings with small random values
            if 'wpe.weight' in missing_keys:
                print(f"Initializing missing positional embeddings (wpe)")
                nn.init.normal_(model.wpe.weight, mean=0.0, std=0.02)
            
            if missing_keys:
                print(f"Loaded checkpoint from step {step} (missing keys: {missing_keys})")
            else:
                print(f"Loaded checkpoint from step {step}")
            break

    model.to(device)
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())}")

    # Initialize Data
    train_loader = Dolma3Dataset.get_loader(batch_size=BATCH_SIZE, seq_len=SEQ_LEN, tokenizer_name=TOKENIZER_MODE)
    train_iter = iter(train_loader)
    val_loader = Dolma3Dataset.get_loader(batch_size=BATCH_SIZE, seq_len=SEQ_LEN, split="train", tokenizer_name=TOKENIZER_MODE)

    # Optimizer & Scheduler
    param_groups = [
        {'params': [p for n, p in model.named_parameters() if 'target_setpoint' not in n]},
        {'params': [model.target_setpoint], 'lr': 1e-5}  # 100x slower than main LR
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=1e-3, betas=(0.9, 0.95), weight_decay=1e-1)

    # TensorBoard
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=f"runs/bdh_experiment{stamp}")
    
    # Hessian Metrics
    # We use a separate loader for Hessian calculation to ensure consistent batch
    hessian_loader = Dolma3Dataset.get_loader(batch_size=4, seq_len=SEQ_LEN, split="train", tokenizer_name=TOKENIZER_MODE) # Small batch for HVP memory safety
    from hessian_metrics import HessianMetrics
    # Initialize lazily or pass loader
    
    # Training Loop
    model.train()
    pbar = tqdm(range(TOTAL_STEPS))
    avg_loss = 0.0
    total_tokens = 0

    for step in pbar:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader) # Restart if needed (unlikely with streaming)
            x, y = next(train_iter)
            
        x, y = x.to(device), y.to(device)
        
        # Scheduler update
        lr = get_lr(step, TOTAL_STEPS)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            
        # Forward pass
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Logging
        if avg_loss == 0:
            avg_loss = loss.item()
        else:
            avg_loss = 0.99 * avg_loss + 0.01 * loss.item()
        
        # Calculate Perplexity
        ppl = math.exp(loss.item())
        
        writer.add_scalar("Training/Loss", loss.item(), step)
        writer.add_scalar("Training/Perplexity", ppl, step)
        writer.add_scalar("Training/LR", lr, step)
        if hasattr(model, 'last_sparsity'):
            writer.add_scalar("Network/Sparsity", model.last_sparsity, step)
        
        # Agential dynamics metrics
        if hasattr(model, 'last_stress_mean'):
            writer.add_scalar("Agential/Stress_Mean", model.last_stress_mean.item(), step)
            writer.add_scalar("Agential/Stress_Std", model.last_stress_std.item(), step)
            writer.add_scalar("Agential/Stress_Max", model.last_stress_max.item(), step)
            writer.add_scalar("Agential/Hidden_Norm", model.last_hidden_norm.item(), step)
            writer.add_scalar("Agential/Setpoint_Norm", model.last_setpoint_norm.item(), step)
            
        total_tokens += x.shape[0] * x.shape[1]

        pbar.set_description(f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | PPL: {ppl:.2f} | Tokens: {total_tokens:.2e}")
        
        if step > 0 and step % SAVE_INTERVAL == 0:
            ckpt_path = f"checkpoint_step_{step}.pt"
            torch.save(model.state_dict(), ckpt_path)
            
            # Compute Hessian Metrics (Expensive, do periodically)
            print("\nComputing Hessian Metrics...")
            # Re-init metrics class to grab fresh batch from loader
            h_metrics = HessianMetrics(model, F.cross_entropy, hessian_loader, device)
            metrics = h_metrics.compute_metrics()
            if metrics:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                print(f"Hessian Metrics: {metrics}")
            print("Done computing metrics.")

        if step > 0 and step % VAL_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                val_loss = 0.0
                val_steps = 100
                for i, (x, y) in enumerate(tqdm(val_loader, leave=False)):
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
                    val_loss += loss.item()
                    val_steps -= 1
                    if val_steps == 0:
                        break
                val_loss /= 100
                val_ppl = math.exp(val_loss)
                writer.add_scalar("Validation/Loss", val_loss, step)
                writer.add_scalar("Validation/Perplexity", val_ppl, step)
                pbar.set_postfix({"val_loss": val_loss})
            model.train()

    print("Training Complete.")
    torch.save(model.state_dict(), "final_model.pt")
    writer.close()

if __name__ == "__main__":
    main()
