# ARSVD

Code for [Low-Rank Matrix Approximation for Neural Network Compression](https://arxiv.org/abs/2504.20078) by Kalyan Cherukuri and Aarav Lala.

Each weight matrix is split with SVD. The rank of each layer is the smallest k that keeps a fraction tau of its spectral entropy.

```python
from arsvd import compress

small = compress(model, tau=0.8)
```
