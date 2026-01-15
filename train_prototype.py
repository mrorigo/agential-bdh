"""
Training script for AgentialBDHPrototype - Prototype-Based Context-Dependent Goals

This is separate from main.py to allow parallel experimentation.
Run with: uv run python train_prototype.py
"""

from datetime import datetime
import torch
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
import os
import math

from torch.utils.tensorboard import SummaryWriter
from model import AgentialBDHPrototypeDiffAttn
from dataset import Dolma3Dataset

# Config
MODEL_N = 8192
MODEL_D = 384
MODEL_H = 4
MODEL_L = 9
N_PROTOTYPES = 8  # Number of goal prototypes
BATCH_SIZE = 32
SEQ_LEN = 128
TOTAL_STEPS = 50001
VAL_INTERVAL = 1000
SAVE_INTERVAL = 1000

TOKENIZER_MODE = "custom"  # "byte", "gpt2", or "custom"

if TOKENIZER_MODE == "gpt2":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    VOCAB_SIZE = tokenizer.vocab_size + 1 
elif TOKENIZER_MODE == "custom":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("./custom_tokenizer")
    VOCAB_SIZE = tokenizer.vocab_size
else:
    VOCAB_SIZE = 256


def get_lr(step, total_steps, warmup_steps=1000, max_lr=1e-3, min_lr=5e-5):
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
    print(f"Prototype Mode: {N_PROTOTYPES} prototypes")

    # Initialize Model
    model = AgentialBDHPrototypeDiffAttn(
        n=MODEL_N, d=MODEL_D, h=MODEL_H, L=MODEL_L, 
        max_seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE,
        n_prototypes=N_PROTOTYPES
    )

    # Try to load checkpoint
    start_step = 0
    for step in range(TOTAL_STEPS-1, 0, -SAVE_INTERVAL):
        ckpt_path = f"checkpoint_prototype_step_{step}.pt"
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path)
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
            
            if missing_keys:
                print(f"Loaded checkpoint from step {step} (missing keys: {missing_keys})")
                # Initialize any missing weights
                for key in missing_keys:
                    if 'prototypes' in key:
                        print("Initializing missing prototypes")
                        nn.init.normal_(model.prototypes, mean=0.0, std=0.02)
                    elif 'router' in key:
                        print("Initializing missing router weights")
                        # Router will be initialized by default
            else:
                print(f"Loaded checkpoint from step {step}")
            start_step = step
            break

    model.to(device)
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())}")

    # Initialize Data
    train_loader = Dolma3Dataset.get_loader(batch_size=BATCH_SIZE, seq_len=SEQ_LEN, tokenizer_name=TOKENIZER_MODE)
    train_iter = iter(train_loader)
    val_loader = Dolma3Dataset.get_loader(batch_size=BATCH_SIZE, seq_len=SEQ_LEN, split="train", tokenizer_name=TOKENIZER_MODE)

    # Optimizer with separate learning rates:
    # - Prototypes: SLOW (1e-5) - these are the stable attractors
    # - Router: NORMAL (1e-3) - this adapts quickly to context
    # - Everything else: NORMAL (1e-3)
    prototype_params = [model.prototypes]
    router_params = list(model.router.parameters()) + [model.temperature]
    other_params = [p for n, p in model.named_parameters() 
                    if 'prototypes' not in n and 'router' not in n and 'temperature' not in n]
    
    param_groups = [
        {'params': other_params, 'lr': 1e-3},
        {'params': router_params, 'lr': 1e-3},  # Router learns fast
        {'params': prototype_params, 'lr': 1e-5}  # Prototypes learn slow
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=1e-3, betas=(0.9, 0.95), weight_decay=1e-1)

    # TensorBoard
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=f"runs/prototype_experiment_{stamp}")
    
    # Hessian Metrics (optional - expensive)
    hessian_loader = Dolma3Dataset.get_loader(batch_size=4, seq_len=SEQ_LEN, split="train", tokenizer_name=TOKENIZER_MODE)
    from hessian_metrics import HessianMetrics
    
    # Training Loop
    model.train()
    pbar = tqdm(range(start_step, TOTAL_STEPS))
    avg_loss = 0
    total_tokens = start_step * BATCH_SIZE * SEQ_LEN
    
    for step in pbar:
        # Get batch
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
            
        x, y = x.to(device), y.to(device)
        
        # Scheduler
        lr = get_lr(step, TOTAL_STEPS)
        for i, param_group in enumerate(optimizer.param_groups):
            if i == 2:  # Prototype group
                param_group['lr'] = lr * 0.01  # Keep 100x slower
            else:
                param_group['lr'] = lr
            
        # Forward
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Logging
        if avg_loss == 0:
            avg_loss = loss.item()
        else:
            avg_loss = 0.99 * avg_loss + 0.01 * loss.item()
        
        ppl = math.exp(loss.item())
        
        writer.add_scalar("Training/Loss", loss.item(), step)
        writer.add_scalar("Training/Perplexity", ppl, step)
        writer.add_scalar("Training/LR", lr, step)
        
        if hasattr(model, 'last_sparsity'):
            writer.add_scalar("Network/Sparsity", model.last_sparsity, step)
        
        # Agential/Prototype metrics
        if hasattr(model, 'last_stress_mean'):
            writer.add_scalar("Agential/Stress_Mean", model.last_stress_mean.item(), step)
            writer.add_scalar("Agential/Stress_Std", model.last_stress_std.item(), step)
            writer.add_scalar("Agential/Stress_Max", model.last_stress_max.item(), step)
            writer.add_scalar("Agential/Hidden_Norm", model.last_hidden_norm.item(), step)
            writer.add_scalar("Agential/Target_Norm", model.last_target_norm.item(), step)
        
        # Prototype-specific metrics
        if hasattr(model, 'last_prototype_entropy'):
            writer.add_scalar("Prototype/Routing_Entropy", model.last_prototype_entropy.item(), step)
            writer.add_scalar("Prototype/Temperature", model.last_temperature.item(), step)
            
            # Log individual prototype usage (average weight per prototype)
            if step % 100 == 0:  # Every 100 steps to reduce overhead
                avg_weights = model.last_prototype_weights.mean(dim=0)  # [n_prototypes]
                for i, w in enumerate(avg_weights):
                    writer.add_scalar(f"Prototype/Weight_{i}", w.item(), step)
            
        total_tokens += x.shape[0] * x.shape[1]
        pbar.set_description(f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | PPL: {ppl:.2f} | Tokens: {total_tokens:.2e}")
        
        # Checkpointing
        if step > 0 and step % SAVE_INTERVAL == 0:
            ckpt_path = f"checkpoint_prototype_step_{step}.pt"
            torch.save(model.state_dict(), ckpt_path)
            
            # Validation
            model.eval()
            val_losses = []
            val_iter = iter(val_loader)
            for _ in range(10):
                try:
                    vx, vy = next(val_iter)
                except StopIteration:
                    break
                vx, vy = vx.to(device), vy.to(device)
                with torch.no_grad():
                    vlogits = model(vx)
                    vloss = F.cross_entropy(vlogits.view(-1, VOCAB_SIZE), vy.view(-1))
                    val_losses.append(vloss.item())
            if val_losses:
                val_loss = sum(val_losses) / len(val_losses)
                writer.add_scalar("Validation/Loss", val_loss, step)
                pbar.set_postfix(val_loss=f"{val_loss:.2f}")
            model.train()
            
            # Hessian Metrics (periodically)
            if step % (SAVE_INTERVAL * 2) == 0:  # Every 2 saves
                print("\nComputing Hessian Metrics...")
                h_metrics = HessianMetrics(model, F.cross_entropy, hessian_loader, device)
                metrics = h_metrics.compute_metrics()
                if metrics:
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, step)
                    print(f"Hessian Metrics: {metrics}")
                print("Done computing metrics.")

    writer.close()
    print("Training complete!")


if __name__ == "__main__":
    main()
