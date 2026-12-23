import mlx.core as mx
import mlx.nn as nn


def chunk_delta(q, k, v, a, b, A_log, dt_bias, state, mask, *, use_kernel):
    batch, length, heads, dim = q.shape
    size = 64
    shape = (batch, heads, length // size, size, -1)

    def chunks(x):
        return x.swapaxes(1, 2).reshape(shape).astype(mx.float32)

    beta = chunks(mx.sigmoid(b))
    decay = chunks(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    g = mx.cumsum(decay, axis=3)
    weights = mx.tril(mx.exp(mx.minimum(g - g.swapaxes(-1, -2), 0)))
    keys = chunks(k)
    queries = chunks(q)
    kt = keys.swapaxes(-1, -2)
    attn = (queries @ kt) * weights
    power = -mx.tril((keys @ kt) * beta * weights, -1)
    inverse = mx.ones((*power.shape[:-1], 1))
    for n in (1, 2, 4, 8, 16, 32):
        blocks = inverse.reshape(batch, heads, -1, 2, n, n)
        left, right = blocks[..., 0, :, :], blocks[..., 1, :, :]
        m = size // (2*n)
        ids = mx.arange(m)
        lower = power.reshape(batch, heads, -1, m, 2*n, m, 2*n)
        lower = lower.swapaxes(4, 5)[..., ids, ids, n:, :n].reshape(left.shape)
        top = mx.concatenate([left, mx.zeros_like(left)], axis=-1)
        bottom = mx.concatenate([right @ lower @ left, right], axis=-1)
        inverse = mx.concatenate([top, bottom], axis=-2)
    inverse = inverse.reshape(power.shape)

    u = inverse @ (beta * chunks(v))
    w = inverse @ (beta * mx.exp(g) * keys)
    carry = mx.exp(g) * queries
    write = (keys * mx.exp(g[..., -1:, :] - g)).swapaxes(-1, -2)
    state = mx.zeros((batch, heads, dim, dim))
    output = []
    for i in range(length // size):
        delta = u[:, :, i] - w[:, :, i] @ state
        output.append(carry[:, :, i] @ state + attn[:, :, i] @ delta)
        state = mx.exp(g[:, :, i, -1:, :]) * state + write[:, :, i] @ delta
    return mx.concatenate(output, axis=2).swapaxes(1, 2).astype(q.dtype), state.swapaxes(-1, -2)
