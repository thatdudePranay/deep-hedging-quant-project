import torch

class EuropeanCall:
    def __init__(self, K):
        self.K = K

    def payoff(self, S):                       # S: (B, n+1, d)
        return (S[:, -1, 0] - self.K).clamp(min=0)

    def alive(self, S):                        # (B, n); all True for European
        return torch.ones(S.shape[0], S.shape[1] - 1, dtype=torch.bool, device=S.device)
    