import torch


def rank(s, tau):
    p = s / s.sum()
    h = p.cumsum(0)
    return int((h >= tau * h[-1]).int().argmax()) + 1
