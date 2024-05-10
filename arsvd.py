import torch


def rank(s, tau):
    p = s / s.sum()
    h = p.cumsum(0)
    return int((h >= tau * h[-1]).int().argmax()) + 1


def split(w, tau):
    # w ~ b @ a, sqrt(s) goes to each side
    u, s, v = torch.linalg.svd(w.double(), full_matrices=False)
    k = rank(s, tau)
    root = s[:k].sqrt()
    return root[:, None] * v[:k], u[:, :k] * root
