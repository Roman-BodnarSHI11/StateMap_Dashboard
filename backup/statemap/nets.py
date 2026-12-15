"""Нейромережеві моделі проєкції: автокодувальник і параметричний UMAP (PyTorch)."""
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


def _batches(n, size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def train_autoencoder(X, dim, epochs=25, batch=512, lr=1e-3, seed=42, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(X.reshape(len(X), -1))
    model = AutoEncoder(X.shape[1], dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        total = 0.0
        for idx in _batches(len(X), batch, rng):
            xb = X[idx]
            _, rec = model(xb)
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"    AE{dim}D епоха {ep + 1}/{epochs}: MSE {total / len(X):.5f}")
    return model.eval()


def train_parametric_umap(X, dim, n_neighbors=15, min_dist=0.1, steps=4000, batch=1024, neg=5, lr=1e-3,
                          seed=42, log=print):
    """Параметричний UMAP (Sainburg et al., 2021): кодувальник навчається з функцією втрат UMAP –
    перехресною ентропією між нечітким графом сусідства вхідного простору і подібностями в проєкції."""
    from umap.umap_ import find_ab_params, fuzzy_simplicial_set

    flat = X.reshape(len(X), -1)
    graph, _, _ = fuzzy_simplicial_set(flat, n_neighbors, np.random.RandomState(seed), "euclidean")
    graph = graph.tocoo()
    keep = graph.data >= graph.data.max() / 200          # як в umap-learn: відкидаються найслабші ребра
    head, tail, weight = graph.row[keep], graph.col[keep], graph.data[keep]
    p = weight / weight.sum()
    a, b = find_ab_params(1.0, min_dist)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.from_numpy(flat)
    enc = Encoder(flat.shape[1], dim)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    eps = 1e-4
    for step in range(steps):
        e = rng.choice(len(p), size=batch, p=p)
        i, j = head[e], tail[e]
        k = rng.integers(0, len(flat), size=batch * neg)
        zi, zj, zk = enc(Xt[i]), enc(Xt[j]), enc(Xt[k])
        d_pos = ((zi - zj) ** 2).sum(1)
        d_neg = ((zi.repeat_interleave(neg, 0) - zk) ** 2).sum(1)
        q_pos = 1 / (1 + a * d_pos.clamp_min(eps) ** b)
        q_neg = 1 / (1 + a * d_neg.clamp_min(eps) ** b)
        loss = -torch.log(q_pos.clamp_min(eps)).mean() - neg * torch.log((1 - q_neg).clamp_min(eps)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"    PUMAP{dim}D крок {step + 1}/{steps}: втрати {loss.item():.4f}")
    return enc.eval()


@torch.no_grad()
def run(net, X, batch=8192):
    """Прогін мережі по вікнах X (n, w, d) пакетами; повертає numpy (для автокодувальника – z і відновлення)."""
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch]).reshape(min(batch, len(X) - i), -1))
        out = net(xb)
        outs.append(tuple(o.numpy() for o in out) if isinstance(out, tuple) else out.numpy())
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate(parts) for parts in zip(*outs))
    return np.concatenate(outs)
