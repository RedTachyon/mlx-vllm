import mlx.core as mx
import mlx.nn as nn


class Sampler(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: mx.array, temperatures: mx.array):
        logits = logits.astype(mx.float32)
        greedy_tokens = mx.argmax(logits, axis=-1)

        # temperature scaling (broadcast over vocab dim)
        logits = logits / temperatures[:, None]

        # probabilities
        probs = mx.softmax(logits, axis=-1)

        # sample via "exponential race": Exp(1) = -log(U), U ~ Uniform(0,1)
        eps = 1e-10
        u = mx.random.uniform(low=eps, high=1.0, shape=probs.shape)
        exp_noise = -mx.log(u)  # ~ Exp(1)
        sample_tokens = mx.argmax(probs / (exp_noise + eps), axis=-1)

        # when temperature == 0, fall back to greedy
        return mx.where(temperatures == 0, greedy_tokens, sample_tokens)
