"""NumPy twin of the GRU network.

Same shapes as ``stylus.learning.model``. This is the path used when the CPU
has no AVX, because the PyTorch wheel would be unsafe to import. Training is
plain Adam on hand-written gradients, batch size 1.
"""

from __future__ import annotations

import math

import numpy as np

from stylus.learning.model import HIDDEN, PARAM_COUNT
from stylus.learning.tokenize import VOCAB


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


class NumpyLM:
    def __init__(self, seed: int = 0) -> None:
        rng = np.random.Generator(np.random.PCG64(seed))
        scale = 1.0 / math.sqrt(HIDDEN)
        self.hidden = HIDDEN
        self.embed = rng.uniform(-scale, scale, size=(VOCAB, HIDDEN)).astype(np.float32)
        self.W_ih = rng.uniform(-scale, scale, size=(3 * HIDDEN, HIDDEN)).astype(np.float32)
        self.W_hh = rng.uniform(-scale, scale, size=(3 * HIDDEN, HIDDEN)).astype(np.float32)
        self.b_ih = np.zeros(3 * HIDDEN, dtype=np.float32)
        self.b_hh = np.zeros(3 * HIDDEN, dtype=np.float32)
        self.W_head = rng.uniform(-scale, scale, size=(VOCAB, HIDDEN)).astype(np.float32)
        self.b_head = np.zeros(VOCAB, dtype=np.float32)
        self.W_q = rng.uniform(-scale, scale, size=(3, HIDDEN)).astype(np.float32)
        self.b_q = np.zeros(3, dtype=np.float32)
        self._adam_t = 0
        self._mom: dict[str, np.ndarray] = {}
        self._var: dict[str, np.ndarray] = {}
        self._zero_grads()

    @classmethod
    def from_torch(cls, module) -> NumpyLM:
        model = cls(seed=0)
        state = {name: tensor.detach().cpu().numpy().astype(np.float32) for name, tensor in module.state_dict().items()}
        model.embed = state["embed.weight"].copy()
        model.W_ih = state["gru.weight_ih_l0"].copy()
        model.W_hh = state["gru.weight_hh_l0"].copy()
        model.b_ih = state["gru.bias_ih_l0"].copy()
        model.b_hh = state["gru.bias_hh_l0"].copy()
        model.W_head = state["head.weight"].copy()
        model.b_head = state["head.bias"].copy()
        model.W_q = state["quality.weight"].copy()
        model.b_q = state["quality.bias"].copy()
        return model

    def param_count(self) -> int:
        total = 0
        for name in self._names():
            total += int(getattr(self, name).size)
        if total != PARAM_COUNT:
            raise RuntimeError(f"numpy parameter count is {total}, expected {PARAM_COUNT}")
        return total

    def _names(self) -> tuple[str, ...]:
        return ("embed", "W_ih", "W_hh", "b_ih", "b_hh", "W_head", "b_head", "W_q", "b_q")

    def _zero_grads(self) -> None:
        for name in self._names():
            setattr(self, "d_" + name, np.zeros_like(getattr(self, name)))

    def logits(self, ids: list[int]) -> np.ndarray:
        hidden = np.zeros(self.hidden, dtype=np.float32)
        rows = []
        for token in ids:
            hidden = self._step(self.embed[token], hidden)[0]
            rows.append(self.W_head @ hidden + self.b_head)
        return np.stack(rows, axis=0)

    def _step(self, token_vec: np.ndarray, hidden: np.ndarray):
        gates_x = self.W_ih @ token_vec + self.b_ih
        gates_h = self.W_hh @ hidden + self.b_hh
        width = self.hidden
        reset = _sigmoid(gates_x[:width] + gates_h[:width])
        update = _sigmoid(gates_x[width : 2 * width] + gates_h[width : 2 * width])
        new = np.tanh(gates_x[2 * width :] + reset * gates_h[2 * width :])
        nxt = (1.0 - update) * new + update * hidden
        cache = {
            "x": token_vec,
            "h": hidden,
            "r": reset,
            "z": update,
            "n": new,
            "hn": gates_h[2 * width :],
        }
        return nxt, cache

    def backward(self, ids: list[int], rating_index: int | None, learn_lm: bool) -> float:
        """Store gradients for one sequence. Does not change weights."""

        self._zero_grads()
        caches = []
        hiddens = []
        hidden = np.zeros(self.hidden, dtype=np.float32)
        for token in ids:
            vector = self.embed[token]
            hidden, cache = self._step(vector, hidden)
            cache["tok"] = token
            caches.append(cache)
            hiddens.append(hidden.copy())
        logits = np.stack([self.W_head @ row + self.b_head for row in hiddens], axis=0)
        total = 0.0
        dh_at = [np.zeros(self.hidden, dtype=np.float32) for _ in ids]
        if learn_lm and len(ids) >= 2:
            loss, dlogit = _mean_ce_grad(logits[:-1], np.asarray(ids[1:], dtype=np.int64))
            total += loss
            for index in range(len(ids) - 1):
                self.d_W_head += np.outer(dlogit[index], hiddens[index])
                self.d_b_head += dlogit[index]
                dh_at[index] += self.W_head.T @ dlogit[index]
        if rating_index is not None:
            quality = self.W_q @ hiddens[-1] + self.b_q
            q_loss, d_quality = _mean_ce_grad(quality[None, :], np.asarray([rating_index], dtype=np.int64))
            total += q_loss
            self.d_W_q += np.outer(d_quality[0], hiddens[-1])
            self.d_b_q += d_quality[0]
            dh_at[-1] += self.W_q.T @ d_quality[0]
        dh_next = np.zeros(self.hidden, dtype=np.float32)
        for index in reversed(range(len(ids))):
            dx, dh_next = self._backward_step(caches[index], dh_at[index] + dh_next)
            self.d_embed[ids[index]] += dx
        return float(total)

    def _backward_step(self, cache: dict, dh_new: np.ndarray):
        token_vec = cache["x"]
        hidden = cache["h"]
        reset = cache["r"]
        update = cache["z"]
        new = cache["n"]
        hidden_gate = cache["hn"]
        d_update = (hidden - new) * dh_new
        d_new = (1.0 - update) * dh_new
        dh = update * dh_new
        d_new_pre = d_new * (1.0 - new * new)
        d_hidden_gate = d_new_pre * reset
        d_reset = d_new_pre * hidden_gate
        d_update_pre = d_update * update * (1.0 - update)
        d_reset_pre = d_reset * reset * (1.0 - reset)
        d_gates_x = np.concatenate([d_reset_pre, d_update_pre, d_new_pre]).astype(np.float32)
        d_gates_h = np.concatenate([d_reset_pre, d_update_pre, d_hidden_gate]).astype(np.float32)
        self.d_W_ih += np.outer(d_gates_x, token_vec)
        self.d_W_hh += np.outer(d_gates_h, hidden)
        self.d_b_ih += d_gates_x
        self.d_b_hh += d_gates_h
        dx = self.W_ih.T @ d_gates_x
        dh = dh + self.W_hh.T @ d_gates_h
        return dx.astype(np.float32), dh.astype(np.float32)

    def apply(self, learning_rate: float = 3e-4) -> None:
        self._adam_t += 1
        scale = _clip_scale(self)
        step = self._adam_t
        for name in self._names():
            grad = getattr(self, "d_" + name) * scale
            param = getattr(self, name)
            moment = self._mom.get(name)
            variance = self._var.get(name)
            if moment is None:
                moment = np.zeros_like(param)
                variance = np.zeros_like(param)
            moment = 0.9 * moment + 0.1 * grad
            variance = 0.999 * variance + 0.001 * (grad * grad)
            self._mom[name] = moment
            self._var[name] = variance
            mhat = moment / (1.0 - 0.9**step)
            vhat = variance / (1.0 - 0.999**step)
            param -= learning_rate * mhat / (np.sqrt(vhat) + 1e-8)

    def loss_and_step(self, ids: list[int], rating_index: int | None, learn_lm: bool) -> float:
        loss = self.backward(ids, rating_index, learn_lm)
        self.apply()
        return loss

    def quantized_head(self, hidden: np.ndarray) -> np.ndarray:
        """Int8 matrix-vector product for the next-byte head, dequantized."""

        scale = max(float(np.max(np.abs(self.W_head))), 1e-8) / 127.0
        quantized = np.clip(np.round(self.W_head / scale), -127, 127).astype(np.int8)
        product = quantized.astype(np.float32) @ hidden
        return product * scale + self.b_head


def _mean_ce_grad(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    count = logits.shape[0]
    grad = np.zeros_like(logits)
    loss = 0.0
    for index in range(count):
        shifted = logits[index] - np.max(logits[index])
        exp = np.exp(shifted)
        probs = exp / exp.sum()
        loss += -math.log(max(float(probs[targets[index]]), 1e-12))
        row = probs.copy()
        row[targets[index]] -= 1.0
        grad[index] = row / count
    return loss / count, grad.astype(np.float32)


def _clip_scale(model: NumpyLM, limit: float = 1.0) -> float:
    squares = 0.0
    for name in model._names():
        grad = getattr(model, "d_" + name)
        squares += float(np.sum(grad * grad))
    norm = math.sqrt(squares)
    if norm <= limit or norm == 0.0:
        return 1.0
    return limit / norm
