import copy

import torch
from torch import nn


def rank(s, tau):
    # smallest k whose partial entropy reaches tau of the total
    p = s / s.sum()
    h = torch.special.entr(p).cumsum(0)
    return int((h >= tau * h[-1]).int().argmax()) + 1


def split(w, tau):
    # w ~ b @ a, sqrt(s) goes to each side
    u, s, v = torch.linalg.svd(w.double(), full_matrices=False)
    k = rank(s, tau)
    root = s[:k].sqrt()
    return root[:, None] * v[:k], u[:, :k] * root


def factorize(layer, tau):
    w = layer.weight.detach().flatten(1)
    a, b = split(w, tau)
    k, (m, n) = len(a), w.shape
    if k * (m + n) >= m * n:  # no savings, keep it dense
        return layer
    bias = layer.bias is not None
    if isinstance(layer, nn.Linear):
        first = nn.Linear(n, k, bias=False)
        second = nn.Linear(k, m, bias=bias)
    else:
        first = nn.Conv2d(layer.in_channels, k, layer.kernel_size, layer.stride,
                          layer.padding, layer.dilation, bias=False,
                          padding_mode=layer.padding_mode)
        second = nn.Conv2d(k, m, 1, bias=bias)
    first.weight.data = a.reshape(first.weight.shape).to(w)
    second.weight.data = b.reshape(second.weight.shape).to(w)
    if bias:
        second.bias.data = layer.bias.detach().clone()
    return nn.Sequential(first, second)


def compress(model, tau):
    model = copy.deepcopy(model)
    for name, layer in list(model.named_modules()):
        if name and type(layer) in (nn.Linear, nn.Conv2d) and getattr(layer, "groups", 1) == 1:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, factorize(layer, tau))
    return model
