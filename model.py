import torch
import torch.nn as nn
import torch.nn.functional as F


# Linear Attention (Hebbian Dynamics)
class LinearAttention(nn.Module):
    def forward(self, Q, K, V):
        # dot-product in high neuron space (B, H, T, T)
        attn_map = (Q @ K.transpose(-1, -2)).tril(diagonal=-1)
        return attn_map @ V 

# Differential Linear Attention (noise-cancelling Hebbian Dynamics)
# This variant computes the full attention matrix;
# Space: O(T²) — impossible for T=100k
# Time: O(T² × d)
class DifferentialLinearAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # Lambda is a learnable scalar initialized to cancel common-mode noise
        self.lambda_param = nn.Parameter(torch.tensor(0.8)) 

    def forward(self, Q, K, V):
        # Q, K shape: [B, H, T, N//H]. V is v_ast: [B, 1, T, D]
        # Split neuron activations into two denoising channels 
        q1, q2 = torch.chunk(Q, 2, dim=-1)
        k1, k2 = torch.chunk(K, 2, dim=-1)
        
        # Calculate two separate linear attention maps 
        attn1 = (q1 @ k1.transpose(-1, -2)).tril(diagonal=-1)
        attn2 = (q2 @ k2.transpose(-1, -2)).tril(diagonal=-1)
        
        # The subtraction cancels irrelevant context "noise" 
        # Multiplied by (1 - lambda_init) to align gradient flow 
        return (attn1 - self.lambda_param * attn2) @ V 

# The BDH-GPU Base (Normal BDH)
class BDHCore(nn.Module):
    def __init__(self, n=4096, d=256, h=4, L=6, vocab_size=256, max_seq_len=2048, use_diff_attn=False):
        super().__init__()
        self.n, self.d, self.h, self.L = n, d, h, L
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(max_seq_len, d)  # Learned positional embeddings
        self.encoder = nn.Parameter(torch.randn(n, d) * 0.02)
        self.decoder_x = nn.Parameter(torch.randn(h, d, n // h) * 0.02)
        self.decoder_y = nn.Parameter(torch.randn(h, d, n // h) * 0.02)
        self.readout = nn.Parameter(torch.randn(d, vocab_size) * 0.02)
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = DifferentialLinearAttention() if use_diff_attn else LinearAttention()

    def forward(self, idx, return_hidden=False):
        B, T = idx.size()
        # Create position indices
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)  # [1, T]
        # Add token and positional embeddings
        v_ast = self.ln(self.wte(idx) + self.wpe(pos)).unsqueeze(1) 
        
        sparsity_accum = 0.0
        
        for _ in range(self.L):
            x = F.relu(v_ast @ self.decoder_x) # Local neuron interaction
            a_ast = self.attn(x, x, v_ast)
            y = F.relu(self.ln(a_ast) @ self.decoder_y) * x # Sparse activation
            
            # Calculate sparsity: fraction of zeros
            sparsity_accum += (y == 0).float().mean()
            
            y_flat = y.transpose(1, 2).reshape(B, 1, T, self.n)
            v_ast = v_ast + self.ln(y_flat @ self.encoder)
            
        self.last_sparsity = sparsity_accum / self.L
            
        hidden = v_ast.squeeze(1)
        logits = hidden @ self.readout
        return (logits, hidden) if return_hidden else logits

class BDHCoreDiffAttn(BDHCore):
    def __init__(self, n=4096, d=256, h=4, L=6, vocab_size=256):
        super().__init__(n=n, d=d, h=h, L=L, vocab_size=vocab_size, use_diff_attn=True)

# Agential BDH
#
# The Agential BDH is a variant of the BDH that includes an internal model of the 'correct' state.
# It uses this model to calculate stress, which is then used to correct the output of the model.
#
# The target setpoint is initialized randomly and is updated during training.
#
class AgentialBDH(BDHCore):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Platonic Target: Internal model of 'correct' state
        self.target_setpoint = nn.Parameter(torch.randn(1, 1, self.d) * 0.02)

    def forward(self, idx, return_hidden=False):
        logits, hidden = super().forward(idx, return_hidden=True)
        # Stress: distance from anatomical attractor
        stress = torch.norm(hidden - self.target_setpoint, dim=-1, keepdim=True)
        
        # Store metrics for logging (detach to avoid graph retention)
        self.last_stress_mean = stress.mean().detach()
        self.last_stress_std = stress.std().detach()
        self.last_stress_max = stress.max().detach()
        self.last_hidden_norm = torch.norm(hidden, dim=-1).mean().detach()
        self.last_setpoint_norm = torch.norm(self.target_setpoint).detach()
        
        # Allostatic correction
        corrected = logits - (0.01 * stress)
        return (corrected, hidden) if return_hidden else corrected

class AgentialBDHDiffAttn(AgentialBDH):
    def __init__(self, n=1024, d=256, h=4, L=6, vocab_size=256):
        super().__init__(n=n, d=d, h=h, L=L, vocab_size=vocab_size, use_diff_attn=True)
