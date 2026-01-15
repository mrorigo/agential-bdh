import torch
import torch.nn.functional as F
import torch.nn as nn
import argparse
import os
import sys

from model import AgentialBDHDiffAttn, AgentialBDHPrototypeDiffAttn, AgentialBDHInputConditionedDiffAttn

# Config matching training
MODEL_N = 4096
MODEL_D = 256
MODEL_H = 4
MODEL_L = 9

def generate(model, prompt_text, max_new_tokens, device, context_length=128, tokenizer_mode="byte"):
    model.eval()
    
    tokenizer = None
    if tokenizer_mode == "gpt2":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        input_ids = tokenizer.encode(prompt_text)
    elif tokenizer_mode == "custom":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("./custom_tokenizer")
        input_ids = tokenizer.encode(prompt_text)
    else:
        # Bytes encoding
        input_ids = list(prompt_text.encode('utf-8'))
        
    x = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0) # [1, T]
    generated_ids = list(input_ids)
    
    print(f"Prompt: '{prompt_text}'")
    print("Generating...", end="", flush=True)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context to trained length
            x_cond = x if x.size(1) <= context_length else x[:, -context_length:]
            
            logits = model(x_cond)
            # Logits: [1, T, Vocab]
            last_logits = logits[:, -1, :] # [1, Vocab]
            
            # Simple sampling or argmax
            # Let's do temperature sampling
            probs = F.softmax(last_logits / 0.8, dim=-1) # Temp 0.8
            
            next_token = torch.multinomial(probs, num_samples=1).item()
            
            generated_ids.append(next_token)
            x = torch.tensor(generated_ids, dtype=torch.long, device=device).unsqueeze(0)
            
            # Stream token to stdout
            if tokenizer_mode == "gpt2" or tokenizer_mode == "custom":
                 # Decode single token (might be partial/messy, ideally decode full buffer but for streaming we try)
                 token_text = tokenizer.decode([next_token])
                 sys.stdout.write(token_text)
                 sys.stdout.flush()
            else:
                sys.stdout.buffer.write(bytes([next_token]))
                sys.stdout.buffer.flush()
                
    print("\n--- DONE ---")
    
    # Decode full sequence
    if tokenizer_mode == "gpt2" or tokenizer_mode == "custom":
        decoded_text = tokenizer.decode(generated_ids)
    else:
        decoded_text = bytes(generated_ids).decode('utf-8', errors='replace')
        
    return decoded_text

def main():
    parser = argparse.ArgumentParser(description="Agential BDH Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="The future of AI is", help="Input prompt")
    parser.add_argument("--length", type=int, default=100, help="Number of tokens/bytes to generate")
    parser.add_argument("--context_length", type=int, default=128, help="Max context window length (trained length)")
    parser.add_argument("--tokenizer", type=str, default="byte", choices=["byte", "gpt2", "custom"], help="Tokenizer mode")
    parser.add_argument("--prototype", action="store_true", help="Use prototype-based goal model")
    parser.add_argument("--n_prototypes", type=int, default=8, help="Number of prototypes (if --prototype)")
    parser.add_argument("--inputcond", action="store_true", help="Use input-conditioned goal model")
    parser.add_argument("--goal_hidden_dim", type=int, default=512, help="Goal network hidden dim (if --inputcond)")
    
    args = parser.parse_args()
    
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Determine Vocab Size
    if args.tokenizer == "gpt2":
         from transformers import AutoTokenizer
         tmp_tokenizer = AutoTokenizer.from_pretrained("gpt2")
         vocab_size = tmp_tokenizer.vocab_size + 1
    elif args.tokenizer == "custom":
         from transformers import AutoTokenizer
         tmp_tokenizer = AutoTokenizer.from_pretrained("./custom_tokenizer")
         vocab_size = tmp_tokenizer.vocab_size
    else:
        vocab_size = 256
        
    print(f"Tokenizer: {args.tokenizer} | Vocab Size: {vocab_size}")
    
    # Init model
    if args.inputcond:
        print(f"Using Input-Conditioned model with goal_hidden_dim={args.goal_hidden_dim}")
        model = AgentialBDHInputConditionedDiffAttn(
            n=MODEL_N, d=MODEL_D, h=MODEL_H, L=MODEL_L, 
            max_seq_len=args.context_length, vocab_size=vocab_size,
            goal_hidden_dim=args.goal_hidden_dim
        )
    elif args.prototype:
        print(f"Using Prototype model with {args.n_prototypes} prototypes")
        model = AgentialBDHPrototypeDiffAttn(
            n=MODEL_N, d=MODEL_D, h=MODEL_H, L=MODEL_L, 
            max_seq_len=args.context_length, vocab_size=vocab_size,
            n_prototypes=args.n_prototypes
        )
    else:
        model = AgentialBDHDiffAttn(n=MODEL_N, d=MODEL_D, h=MODEL_H, L=MODEL_L, max_seq_len=args.context_length, vocab_size=vocab_size)
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint {args.checkpoint} not found.")
        return
        
    print(f"Loading checkpoint: {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    # Initialize missing positional embeddings if needed
    if 'wpe.weight' in missing_keys:
        print("Note: Old checkpoint without positional embeddings. Initializing wpe with zeros.")
        nn.init.normal_(model.wpe.weight, mean=0.0, std=0.02)
    model.to(device)
    
    # Generate
    output = generate(model, args.prompt, args.length, device, args.context_length, tokenizer_mode=args.tokenizer)
    print("\nGenerated Output:\n" + "="*20)
    print(output)
    print("="*20)

if __name__ == "__main__":
    main()
