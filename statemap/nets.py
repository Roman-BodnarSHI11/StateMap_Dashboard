"""Нейромережеві моделі проєкції: архітектури автокодувальника і кодувальника параметричного UMAP (PyTorch) та їх
прогін для інференсу. Навчання мереж – у ноутбуці train.ipynb (CPU або GPU, див. statemap/device.py)."""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(max(1, torch.get_num_threads()))


def mlp(sizes, last_act=False):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """Кодувальник вікна w × d (розгорнутого у вектор) у точку простору проєкції."""

    def __init__(self, n_in, dim, hidden=(512, 128)):
        super().__init__()
        self.net = mlp([n_in, *hidden, dim])

    def forward(self, x):
        return self.net(x.flatten(1))


class AutoEncoder(nn.Module):
    def __init__(self, n_in, dim, hidden=(512, 128)):
        super().__init__()
        self.encoder = Encoder(n_in, dim, hidden)
        self.decoder = mlp([dim, *hidden[::-1], n_in])

    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z)


def build(kind, arch, n_in, dim):
    """Мережа для артефактів: kind – "ae" (автокодувальник) або "pumap" (кодувальник параметричного UMAP)."""
    if arch and arch.get("type") != "mlp":
        raise RuntimeError(f"Артефакти навчено архітектурою {arch.get('type')!r}, якої вже немає в statemap/nets.py – "
                           "перенавчіть моделі в train.ipynb.")
    return AutoEncoder(n_in, dim) if kind == "ae" else Encoder(n_in, dim)


@torch.no_grad()
def run(net, X, batch=8192):
    """Прогін мережі по вікнах X (n, w, d) пакетами на пристрої мережі (CPU або GPU); повертає numpy
    (для автокодувальника – z і відновлення)."""
    dev = next(net.parameters()).device
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch]).reshape(min(batch, len(X) - i), -1)).to(dev)
        out = net(xb)
        outs.append(tuple(o.cpu().numpy() for o in out) if isinstance(out, tuple) else out.cpu().numpy())
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate(parts) for parts in zip(*outs))
    return np.concatenate(outs)
