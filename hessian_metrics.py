import torch
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import LinearOperator

class HessianMetrics:
    def __init__(self, model, criterion, data_loader, device):
        self.model = model
        self.criterion = criterion
        self.data_loader = data_loader
        self.device = device
        
    def get_hvp_operator(self, num_params):
        # Prepare a batch for HVP calculation
        try:
            x, y = next(iter(self.data_loader))
        except StopIteration:
            return None
            
        x, y = x.to(self.device), y.to(self.device)
        
        def matvec(v):
            # Convert vector v back to model parameters shapes
            v_tensor = torch.from_numpy(v).to(self.device).float()
            
            # Reconstruct parameter list from flattened vector
            pointer = 0
            vec_list = []
            for p in self.model.parameters():
                num_param = p.numel()
                vec_list.append(v_tensor[pointer:pointer+num_param].view_as(p))
                pointer += num_param
                
            # Compute HVP
            # 1. Forward & Backward to get gradients
            self.model.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            
            grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=True, retain_graph=True)
            
            # 2. Compute HVP
            # H*v = grad(grad(loss) * v)
            # Dot product of grads and v
            grad_dot_v = sum(torch.sum(g * v_elem) for g, v_elem in zip(grads, vec_list))
            
            # Gradient of that dot product w.r.t parameters = H*v
            hvp = torch.autograd.grad(grad_dot_v, self.model.parameters(), retain_graph=False)
            
            # Flatten HVP result
            hvp_flat = torch.cat([g.contiguous().view(-1) for g in hvp])
            return hvp_flat.cpu().numpy()
            
        return LinearOperator((num_params, num_params), matvec=matvec)

    def compute_metrics(self, n_eigenvalues=20):
        # Count params
        num_params = sum(p.numel() for p in self.model.parameters())
        
        # Get LinearOperator
        A = self.get_hvp_operator(num_params)
        if A is None:
            return None
            
        # Use eigsh (Lanczos) to find smallest and largest eigenvalues
        # Note: 'SA' = Smallest Algebraic, 'LA' = Largest Algebraic
        # We need both ends of the spectrum
        
        # Largest magnitude (Epsilon and Kappa numerator)
        # Note: eigsh with 'BE' (Both Ends) computes k eigenvalues, half from each end.
        evals, _ = eigsh(A, k=n_eigenvalues, which='BE', tol=1e-3)
        
        # Sort eigenvalues
        evals = np.sort(evals)
        
        lambda_min = evals[0]  # Most negative or smallest positive
        lambda_max = evals[-1] # Most positive
        
        # 1. Condition Number (Kappa)
        # Definition varies, but typically abs(max)/abs(min) if we care about curvature scale,
        # or max/min if positive definite. The article implies lambda_max / lambda_min.
        # Handling min approaching zero or negative:
        # If lambda_min is approx 0, kappa -> infinity.
        # If lambda_min < 0, kappa is undefined in standard convex sense, implying saddle.
        # The article says "Condition number kappa = lambda_max / lambda_min". 
        # We'll use absolute values for a "curvature ratio" metric if min is negative, 
        # or raw ratio. Let's return raw but robustly.
        
        kappa = abs(lambda_max / lambda_min) if abs(lambda_min) > 1e-6 else float('inf')
        
        # 2. Eigenvalue Magnitude (Epsilon)
        epsilon = abs(lambda_max)
        
        # 3. Negative Eigenvalue Count (Delta)
        # We only computed 'n_eigenvalues' extreme ones. 
        # We can simply count how many of the computed ones are negative.
        # This is a lower bound on Delta, but useful for detecting saddles.
        delta = np.sum(evals < 0)
        
        return {
            "metrics/Kappa": kappa,
            "metrics/Epsilon": epsilon,
            "metrics/Delta": delta, # This is 'detected' negative eigenvalues among extremes
            "metrics/Lambda_Max": lambda_max,
            "metrics/Lambda_Min": lambda_min
        }
