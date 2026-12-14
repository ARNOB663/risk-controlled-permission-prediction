"""Neural permission scorers (T7), pure PyTorch (no PyTorch Geometric needed: graphs are tiny).

NeuralCF covers the NCF family as configurations:
    NCF     interaction="mlp",      context="embed", no gate / comp / sim  (He et al. 2017, 3-layer MLP)
    NCF-CG  interaction="bilinear", context="gat",   gate + L_comp + L_sim (Liu et al. 2026, Eq. 3-9)
    ablations: context="embed" (w/o GAT), lam_comp=0, lam_sim=0, use_gate=False
Graph models:
    LightGCN (He et al. 2020) and NGCF (Wang et al. 2019) over the user-item graph, extended with
    item-context edges (as NCF-CG did: "BKG-augmented").

Entities (generic over datasets, see ENTITY): data item d = one column, context c = several
columns. The Business Knowledge Graph (BKG) is built from co-occurrence of the context/data values
in the questionnaire metadata (never from labels): nodes = distinct values of each column, an edge
between two values that appear together in a row.

Interface (same as all scorers): fit(df, users) -> self ; predict(df) -> P(allow) in [0, 1].
Gate-forbidden rows get score 0 (NeverAllow) when use_gate=True.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.rules import gate as compliance_gate

ENTITY = {  # data column, context columns
    "wu_iqbal": ("dtype", ["domain", "qid", "tool"]),          # task = the question (65)
    "cider": ("scenario", ["role", "condition", "granularity", "identifiability", "tp_type"]),
    "llm_health": ("info_type", ["question_kind", "target"]),
    "llm_chatbot": ("data", ["recipient", "location", "purpose", "consent", "anonymized", "pii"]),
}


def _binary(df):
    return df[df.label3.isin(["allow", "deny"])]


# ============================================================================ shared plumbing
class _Vocab:
    """Index maps built from ALL rows passed at fit time (ids only, no labels)."""

    def __init__(self, df: pd.DataFrame, data_col: str, ctx_cols: list[str]):
        self.users = {u: i for i, u in enumerate(pd.unique(df.user))}
        self.data_col, self.ctx_cols = data_col, ctx_cols
        # graph nodes: data values + every context value, typed by column
        self.node = {}
        for c in [data_col] + ctx_cols:
            for v in pd.unique(df[c].astype(str)):
                self.node.setdefault((c, v), len(self.node))
        self.data = {v: self.node[(data_col, v)] for v in pd.unique(df[data_col].astype(str))}
        self.items = {it: i for i, it in enumerate(pd.unique(df.item))}

    def user_idx(self, s):  # unseen users -> extra "unknown" row
        return torch.tensor(s.map(self.users).fillna(len(self.users)).astype(int).to_numpy())

    def node_idx(self, df, col):
        key = df[col].astype(str).map(lambda v: self.node.get((col, v), -1)).to_numpy()
        return torch.tensor(key)

    def item_idx(self, s):
        return torch.tensor(s.map(self.items).fillna(len(self.items)).astype(int).to_numpy())

    def edges(self, df) -> torch.Tensor:
        """Undirected co-occurrence edges between the data value and context values of each row
        (and between context values), deduplicated, plus self loops."""
        cols = [self.data_col] + self.ctx_cols
        idx = np.stack([self.node_idx(df, c).numpy() for c in cols], 1)
        e = set()
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                for x, y in set(map(tuple, idx[:, [a, b]].tolist())):
                    if x >= 0 and y >= 0:
                        e.add((x, y)); e.add((y, x))
        n = len(self.node)
        e |= {(i, i) for i in range(n)}
        return torch.tensor(sorted(e)).T  # 2 x E


class GATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al. 2018) on a small dense graph."""

    def __init__(self, k: int, heads: int = 4):
        super().__init__()
        self.h, self.d = heads, k // heads
        self.W = nn.Linear(k, heads * self.d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.d) * 0.1)

    def forward(self, H, mask):  # H: n x k, mask: n x n bool (True = edge)
        Z = self.W(H).view(-1, self.h, self.d)                     # n x h x d
        s = (Z * self.a_src).sum(-1)                               # n x h  (source term)
        t = (Z * self.a_dst).sum(-1)                               # n x h  (target term)
        logits = F.leaky_relu(t.unsqueeze(1) + s.unsqueeze(0), 0.2)  # i (dst) x j (src) x h
        logits = logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        att = torch.softmax(logits, dim=1)                         # over neighbours j
        out = torch.einsum("ijh,jhd->ihd", att, Z).reshape(-1, self.h * self.d)
        return F.relu(out)


def _train_loop(model, step_fn, val_fn, n_train, epochs, patience, batch, lr, wd, seed):
    """val_fn returns a value to MINIMISE (val BCE, or 1 - val accuracy for the paper setting)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = float("inf"), None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=g)
        for i in range(0, n_train, batch):
            opt.zero_grad()
            loss = step_fn(perm[i:i + batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(val_fn())
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return ep + 1


# ============================================================================ NCF family
class _NCFNet(nn.Module):
    def __init__(self, n_users, n_nodes, k, interaction, context, mlp_layers=3):
        super().__init__()
        self.P = nn.Embedding(n_users + 1, k)       # +1 = unknown user
        self.N = nn.Embedding(n_nodes + 1, k)       # graph nodes (data + context values) + unknown
        self.n_nodes = n_nodes
        nn.init.normal_(self.P.weight, 0, 0.1)
        nn.init.normal_(self.N.weight, 0, 0.1)
        self.interaction, self.context = interaction, context
        if context == "gat":
            self.gat = nn.ModuleList([GATLayer(k), GATLayer(k)])
        if interaction == "bilinear":
            self.Wuc = nn.Parameter(torch.randn(k, k) * 0.01)
            self.Wdc = nn.Parameter(torch.randn(k, k) * 0.01)
        else:
            dims = [3 * k] + [k // (2 ** i) for i in range(mlp_layers)]
            layers = []
            for a, b in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(a, b), nn.ReLU()]
            self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], 1))

    def node_states(self, mask):
        H = self.N.weight[: self.n_nodes]           # the unknown row is not part of the graph
        if self.context == "gat":
            for layer in self.gat:
                H = layer(H, mask)
        return H

    def forward(self, u, d, ctx, mask):
        H = self.node_states(mask)
        p, q = self.P(u), self.N(d)                 # q_d: lookup embedding (Eq. 3)
        valid = (ctx >= 0).float().unsqueeze(-1)
        z = (H[ctx.clamp(min=0)] * valid).sum(1) / valid.sum(1).clamp(min=1)  # mean-pool context
        if self.interaction == "bilinear":
            logit = (p * q).sum(-1) + ((p @ self.Wuc) * z).sum(-1) + ((q @ self.Wdc) * z).sum(-1)
        else:
            logit = self.mlp(torch.cat([p, q, z], -1)).squeeze(-1)
        return logit


class NeuralCF:
    def __init__(self, interaction="bilinear", context="gat", use_gate=True, lam_comp=0.5,
                 lam_sim=0.1, theta=0.3, delta=0.6, k=64, lr=1e-3, wd=0.0, epochs=200, patience=20,
                 batch=256, seed=0, val_frac=0.1, device="cpu", stop_on="loss"):
        self.cfg = dict(interaction=interaction, context=context)
        self.stop_on = stop_on  # "loss" (val BCE) or "acc" (val accuracy, as NCF-CG Sect. 4.1)
        self.use_gate, self.lc, self.ls, self.theta, self.delta = use_gate, lam_comp, lam_sim, theta, delta
        self.k, self.lr, self.wd, self.epochs, self.patience = k, lr, wd, epochs, patience
        self.batch, self.seed, self.val_frac, self.device = batch, seed, val_frac, device

    def _tensors(self, df):
        u = self.V.user_idx(df.user)
        d = self.V.node_idx(df, self.V.data_col)
        d = torch.where(d < 0, torch.full_like(d, len(self.V.node)), d)  # unseen data value -> unknown
        ctx = torch.stack([self.V.node_idx(df, c) for c in self.V.ctx_cols], 1)
        return u, d, ctx

    def _sim_pairs(self, b):
        """User pairs with Jaccard(H_u, H_v) > delta over (item, y) histories (Eq. 8); users with
        < 5 decisions excluded."""
        H = b.groupby("user").apply(lambda g: set(zip(g.item, g.y)))
        H = H[H.map(len) >= 5]
        us, sets = list(H.index), list(H.values)
        pairs = []
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                inter = len(sets[i] & sets[j])
                if inter and inter / len(sets[i] | sets[j]) > self.delta:
                    pairs.append((self.V.users[us[i]], self.V.users[us[j]]))
        return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)

    def fit(self, df, users=None):
        name = df.dataset.iloc[0]
        dcol, ccols = ENTITY[name]
        self.name = name
        self.V = _Vocab(df, dcol, ccols)
        n = len(self.V.node)
        E = self.V.edges(df)
        mask = torch.zeros(n, n, dtype=torch.bool)
        mask[E[1], E[0]] = True
        self.mask = mask
        b = _binary(df).reset_index(drop=True)
        rng = np.random.default_rng(self.seed)
        is_val = rng.random(len(b)) < self.val_frac
        u, d, ctx = self._tensors(b)
        y = torch.tensor(b.y.to_numpy(), dtype=torch.float32)
        forb = torch.tensor(compliance_gate(b)) if (self.use_gate or self.lc > 0) else torch.zeros(len(b), dtype=torch.bool)
        tr, va = torch.tensor(~is_val), torch.tensor(is_val)
        tri = torch.nonzero(tr).squeeze(1)
        self.net = _NCFNet(len(self.V.users), n, self.k, **self.cfg)
        pairs = self._sim_pairs(b[~is_val]) if self.ls > 0 else torch.zeros(0, 2, dtype=torch.long)

        def loss_on(idx):
            logit = self.net(u[idx], d[idx], ctx[idx], mask)
            L = F.binary_cross_entropy_with_logits(logit, y[idx])
            if self.lc > 0:
                f = forb[idx]
                if f.any():
                    L = L + self.lc * F.relu(torch.sigmoid(logit[f]) - self.theta).mean()
            if self.ls > 0 and len(pairs):
                pu, pv = self.net.P(pairs[:, 0]), self.net.P(pairs[:, 1])
                L = L + self.ls * ((pu - pv) ** 2).sum(-1).mean()
            return L

        def step(perm):
            return loss_on(tri[perm])

        def val():
            vi = torch.nonzero(va).squeeze(1)
            logit = self.net(u[vi], d[vi], ctx[vi], mask)
            if self.stop_on == "acc":
                return 1.0 - ((logit > 0).float() == y[vi]).float().mean()
            return F.binary_cross_entropy_with_logits(logit, y[vi])

        self.epochs_run = _train_loop(self.net, step, val, len(tri), self.epochs, self.patience,
                                      self.batch, self.lr, self.wd, self.seed)
        return self

    def predict(self, df):
        self.net.eval()
        u, d, ctx = self._tensors(df)
        with torch.no_grad():
            s = torch.sigmoid(self.net(u, d, ctx, self.mask)).numpy()
        if self.use_gate:
            s = np.where(compliance_gate(df), 0.0, s)
        return s


def NCF(**kw):
    return NeuralCF(interaction="mlp", context="embed", use_gate=False, lam_comp=0.0, lam_sim=0.0, **kw)


def NCFCG(**kw):
    return NeuralCF(interaction="bilinear", context="gat", use_gate=True, lam_comp=0.5, lam_sim=0.1, **kw)


# ============================================================================ graph CF
class _GraphNet(nn.Module):
    def __init__(self, n_nodes, k, layers, kind):
        super().__init__()
        self.E = nn.Embedding(n_nodes, k)
        nn.init.normal_(self.E.weight, 0, 0.1)
        self.layers, self.kind = layers, kind
        self.bias = nn.Embedding(n_nodes, 1)
        nn.init.zeros_(self.bias.weight)
        self.b0 = nn.Parameter(torch.zeros(1))
        if kind == "ngcf":
            self.W1 = nn.ModuleList([nn.Linear(k, k) for _ in range(layers)])
            self.W2 = nn.ModuleList([nn.Linear(k, k) for _ in range(layers)])

    def propagate(self, A):
        h = self.E.weight
        outs = [h]
        for l in range(self.layers):
            m = torch.sparse.mm(A, h)
            if self.kind == "ngcf":
                h = F.leaky_relu(self.W1[l](m + h) + self.W2[l](m * h), 0.2)
                h = F.normalize(h, dim=-1)
            else:
                h = m
            outs.append(h)
        return torch.stack(outs).mean(0) if self.kind == "lightgcn" else torch.cat(outs, -1)

    def forward(self, A, u, i):
        H = self.propagate(A)
        hu, hi = H[u], H[i]
        if self.kind == "ngcf":
            k = self.E.weight.shape[1]
            hu, hi = hu.view(len(u), -1, k), hi.view(len(i), -1, k)
        return (hu * hi).flatten(1).sum(-1) + self.bias(u).squeeze(-1) + self.bias(i).squeeze(-1) + self.b0


ITEM_COL = {"wu_iqbal": "dtype", "cider": "item", "llm_health": "item", "llm_chatbot": "item"}


class GraphCF:
    """LightGCN / NGCF on a graph of users + items (+ context nodes linked to items).
    Edges: user-item for every observed (binary) training interaction, item-context from metadata.
    Score: sigma(<h_u, h_i> + b_u + b_i + b0), trained with BCE."""

    def __init__(self, kind="lightgcn", layers=3, k=64, lr=1e-3, wd=1e-5, epochs=200, patience=20,
                 batch=256, seed=0, val_frac=0.1, context=True, stop_on="loss"):
        self.kind, self.L, self.k, self.lr, self.wd = kind, layers, k, lr, wd
        self.stop_on = stop_on
        self.epochs, self.patience, self.batch, self.seed, self.vf = epochs, patience, batch, seed, val_frac
        self.context = context

    def fit(self, df, users=None):
        name = df.dataset.iloc[0]
        dcol, ccols = ENTITY[name]
        # D1: key items by data type, as NCF-CG's CF baselines do (questions are unseen under the
        # question-stratified protocol); other datasets: the item id
        df = df.assign(item=df[ITEM_COL[name]].astype(str))
        self.item_col = ITEM_COL[name]
        U = {u: i for i, u in enumerate(pd.unique(df.user))}
        I = {it: len(U) + j for j, it in enumerate(pd.unique(df.item))}
        C = {}
        ctx_cols = [c for c in [dcol] + ccols if c != self.item_col]
        if self.context:
            for c in ctx_cols:
                for v in pd.unique(df[c].astype(str)):
                    C.setdefault((c, v), len(U) + len(I) + len(C))
        self.U, self.I, self.C = U, I, C
        self.n = len(U) + len(I) + len(C) + 2              # +2: unknown user, unknown item
        self.unk_u, self.unk_i = self.n - 2, self.n - 1
        b = _binary(df).reset_index(drop=True)
        rng = np.random.default_rng(self.seed)
        is_val = rng.random(len(b)) < self.vf
        u = torch.tensor(b.user.map(U).to_numpy())
        i = torch.tensor(b.item.map(I).to_numpy())
        y = torch.tensor(b.y.to_numpy(), dtype=torch.float32)
        tr = ~is_val
        e = set(zip(u[tr].tolist(), i[tr].tolist()))     # user-item edges (training rows only)
        if self.context:  # every (item, context value) pair that occurs in the questionnaire metadata
            for c in ctx_cols:
                for it, v in set(zip(df.item, df[c].astype(str))):
                    e.add((I[it], C[(c, v)]))
        src, dst = zip(*e)
        src, dst = torch.tensor(src + dst), torch.tensor(dst + src)
        deg = torch.bincount(src, minlength=self.n).float().clamp(min=1)
        w = deg[src].rsqrt() * deg[dst].rsqrt()
        self.A = torch.sparse_coo_tensor(torch.stack([dst, src]), w, (self.n, self.n)).coalesce()
        self.net = _GraphNet(self.n, self.k, self.L, self.kind)
        tri = torch.nonzero(torch.tensor(tr)).squeeze(1)
        vai = torch.nonzero(torch.tensor(is_val)).squeeze(1)

        def step(perm):
            idx = tri[perm]
            return F.binary_cross_entropy_with_logits(self.net(self.A, u[idx], i[idx]), y[idx])

        def val():
            logit = self.net(self.A, u[vai], i[vai])
            if self.stop_on == "acc":
                return 1.0 - ((logit > 0).float() == y[vai]).float().mean()
            return F.binary_cross_entropy_with_logits(logit, y[vai])

        self.epochs_run = _train_loop(self.net, step, val, len(tri), self.epochs, self.patience,
                                      self.batch, self.lr, self.wd, self.seed)
        return self

    def predict(self, df):
        u = torch.tensor(df.user.map(self.U).fillna(self.unk_u).astype(int).to_numpy())
        i = torch.tensor(df[self.item_col].astype(str).map(self.I).fillna(self.unk_i).astype(int).to_numpy())
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(self.A, u, i)).numpy()


def LightGCN(**kw):
    return GraphCF(kind="lightgcn", **kw)


def NGCF(**kw):
    return GraphCF(kind="ngcf", **kw)


def CF(**kw):
    """Plain matrix factorisation with biases (= GraphCF with 0 propagation layers, no context)."""
    return GraphCF(kind="lightgcn", layers=0, context=False, **kw)


class AttrLogReg:
    """ABAC-ML learned part (NCF-CG Sect. 4.1): logistic regression over one-hot request attributes
    (data, context columns) plus the user id."""

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, df, users=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import OneHotEncoder
        dcol, ccols = ENTITY[df.dataset.iloc[0]]
        self.cols = ["user", dcol] + ccols
        b = _binary(df)
        self.enc = OneHotEncoder(handle_unknown="ignore")
        X = self.enc.fit_transform(b[self.cols].astype(str))
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(X, b.y.to_numpy())
        return self

    def predict(self, df):
        return self.m.predict_proba(self.enc.transform(df[self.cols].astype(str)))[:, 1]


def ABACML(**kw):
    return Gated(AttrLogReg(**kw))


class Gated:
    """Wrap any scorer with the compliance gate (forbidden -> score 0). ABAC-ML = Gated(LogReg)."""

    def __init__(self, base):
        self.base = base

    def fit(self, df, users=None):
        self.base.fit(df, users)
        return self

    def predict(self, df):
        return np.where(compliance_gate(df), 0.0, self.base.predict(df))
