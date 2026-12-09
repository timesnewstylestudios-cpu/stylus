"""Torch implementation of the small recurrent network.

One GRU layer, byte embeddings, a next-byte head, and a three-way quality
head (good / less good / bad). Weights are created by the constructor.
Nothing here loads a checkpoint from a public corpus.
"""

from __future__ import annotations

from stylus.learning.tokenize import VOCAB

HIDDEN = 192
# embed + GRU (weights and two biases) + next-byte head + quality head.
# 270*192 + 3*192*192*2 + 3*192*2 + 270*192 + 270 + 3*192 + 3
PARAM_COUNT = 326_865


def build_torch_model(seed: int = 0):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, HIDDEN)
            self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, batch_first=True)
            self.head = nn.Linear(HIDDEN, VOCAB)
            self.quality = nn.Linear(HIDDEN, 3)

        def forward(self, tokens):
            hidden, _state = self.gru(self.embed(tokens))
            return self.head(hidden), self.quality(hidden[:, -1, :])

    model = TinyLM()
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != PARAM_COUNT:
        raise RuntimeError(f"parameter count is {count}, expected {PARAM_COUNT}")
    return model


def quantize_linear(model):
    """Dynamic int8 for Linear layers. The GRU stays fp32.

    On some CPUs the quantized linear kernel raises an illegal instruction
    and kills the process. The NumPy backend never calls this. Callers that
    must survive that crash should run it in a subprocess.
    """

    import torch
    from torch import nn

    quantize = getattr(torch.quantization, "quantize_dynamic", None)
    if quantize is None:
        from torch.ao.quantization import quantize_dynamic as quantize
    model.eval()
    return quantize(model, {nn.Linear}, dtype=torch.qint8)
