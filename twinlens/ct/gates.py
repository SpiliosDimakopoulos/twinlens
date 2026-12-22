"""Feature gates on the real model: exact subset effects and their gradients from one forward pass.

Gate g_i scales candidate feature i's *live* activation: every output layer it writes to receives
(1 - g_i) * (base_i - live_i) * W_dec, added to the real MLP output; everything downstream is
recomputed with attention and LayerNorm live. ``base`` is 0 (zero ablation) or a donor activation
(resample ablation). g = 1 is the clean run and g_i = 0 sets feature i to base_i as
``fast.Intervener`` does, so v(S) (candidates outside S at base) is a 0/1 gate vector. Because the
same function is differentiable in g, its gradient at g = 1 is attribution patching (activation
difference times gradient), and gradients at other gates are first-order marginals in that context.

Use inside ``audit.real_model(model)``: the replacement model's permanent hooks detach the MLP
path and the norms, which would make the gradients those of the graph, not of the model.

What keeps it cheap, with the same numbers: only the candidates are encoded, not the whole
dictionary; each position's writes are one small matmul; and ``values`` runs the layers its rows
have in common once, in a batch of one.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

import torch

Feature = tuple[int, int, int]  # (layer, pos, feature_idx)


class Gates:
    def __init__(self, model, prompt, feats: Sequence[Feature], base: torch.Tensor | None = None):
        self.model = model
        self.tokens = model.ensure_tokenized(prompt).reshape(1, -1)
        self.n = len(feats)
        self.n_layers = model.cfg.n_layers
        self.hook_in = model.feature_input_hook
        self.hook_out = model.feature_output_hook.removesuffix(".hook_out_grad")
        self.base = torch.zeros(self.n) if base is None else base.detach().float()
        self.layer_of = torch.tensor([f[0] for f in feats])
        self.layers = {}
        parts: dict[int, list] = {}  # output layer -> (source layer, positions, decoder rows)
        for layer in sorted({f[0] for f in feats}):
            idx = [i for i, f in enumerate(feats) if f[0] == layer]
            pos = torch.tensor([feats[i][1] for i in idx])
            ids = torch.tensor([feats[i][2] for i in idx])
            at = [(int(q), (pos == q).nonzero()[:, 0]) for q in pos.unique()]
            enc = _encoder(model.transcoders, layer, ids)
            self.layers[layer] = {
                "idx": torch.tensor(idx),
                "pos": pos,
                "feat": ids,
                "enc": enc and [(q, k, *(t[k] for t in enc)) for q, k in at],
                "order": torch.cat([k for _, k in at]).argsort(),
            }
            dec = model.transcoders._get_decoder_vectors(layer, ids).detach().float()
            dec = dec if dec.ndim == 3 else dec[:, None, :]  # [n, n_out_layers, d]
            for j in range(dec.shape[1]):
                parts.setdefault(layer + j, []).append((layer, pos, dec[:, j]))
        # per output layer: its source layers, the positions written to, and for each position
        # which of the concatenated sources sit there and their decoder rows
        self.writes = {}
        for out in sorted(parts):
            src, pos, dec = zip(*parts.pop(out), strict=True)
            pos, dec = torch.cat(pos), torch.cat(dec)
            at = [(pos == q).nonzero()[:, 0] for q in pos.unique()]
            self.writes[out] = src, pos.unique(), [(k, dec[k]) for k in at]

    def with_base(self, base: torch.Tensor) -> Gates:
        """The same candidates with another baseline; shares the weights."""
        g = copy.copy(self)
        g.base = base.detach().float()
        return g

    def _live(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Activation of the layer's candidates at MLP input ``x``, [B, n_layer]."""
        g = self.layers[layer]
        if g["enc"] is None:  # not a per-feature function (e.g. TopK): encode them all
            return self.model.transcoders.encode_layer(x.float(), layer)[:, g["pos"], g["feat"]]
        out = []
        for q, _, w, b, threshold in g["enc"]:
            pre = x[:, q].float() @ w.T + b
            out.append(pre * (pre > threshold))
        return torch.cat(out, 1)[:, g["order"]]

    def _forward(
        self,
        gates: torch.Tensor | None = None,
        add: torch.Tensor | None = None,
        embed: torch.Tensor | None = None,
        drop: torch.Tensor | None = None,
        start: int = 0,
        stop: int | None = None,
        prefix: tuple | None = None,
    ):
        """Last-position logits [B, vocab]. ``gates`` or ``add`` ([B, n]): scale the features
        towards base, or add that much activation to each. ``embed`` [B, pos, d] replaces the
        token embeddings. ``drop`` [B]: the layer whose own attention and MLP outputs pass no
        gradient in that row (AtP* GradDrop); values are unchanged. ``stop`` returns the state
        before that layer instead; given back as ``prefix``, the run resumes at ``start``."""
        m = self.model
        B = (gates if gates is not None else add).shape[0]
        resid, change = prefix or (self.tokens, {})
        change = dict(change)  # source layer -> activation change [B, n_layer] or None

        def at_input(x, hook, layer):
            idx = self.layers[layer]["idx"]
            if add is not None:
                change[layer] = add[:, idx]
                return x
            gate = gates[:, idx]
            if gate.requires_grad or bool((gate != 1).any()):
                change[layer] = (1 - gate) * (self.base[idx] - self._live(x, layer))
            else:
                change[layer] = None
            return x

        def cut(x, hook, layer):
            return torch.where((drop == layer)[:, None, None], x.detach(), x)

        def at_output(x, hook, layer):
            if drop is not None:  # before the feature writes, which keep their own gradient
                x = cut(x, hook, layer)
            src, pos, at = self.writes.get(layer, ((), None, None))
            if all(change[l] is None for l in src):
                return x
            d = [
                torch.zeros(B, len(self.layers[l]["idx"])) if c is None else c.expand(B, -1)
                for l, c in ((l, change[l]) for l in src)
            ]
            d = torch.cat(d, 1)
            write = torch.stack([d[:, k] @ dec for k, dec in at], 1)
            return x.index_add(1, pos, write.to(x.dtype))

        hooks = [(f"blocks.{l}.{self.hook_in}", _bind(at_input, l)) for l in self.layers]
        hooks += [
            (f"blocks.{l}.{self.hook_out}", _bind(at_output, l)) for l in range(self.n_layers)
        ]
        if drop is not None:
            hooks += [(f"blocks.{l}.hook_attn_out", _bind(cut, l)) for l in range(self.n_layers)]
        if embed is not None:
            hooks.append(("hook_embed", lambda x, hook: embed.to(x.dtype)))
        x = resid.expand(B, *resid.shape[1:])
        with m.hooks(fwd_hooks=hooks):
            resid = m(
                x,
                start_at_layer=start if prefix else None,
                stop_at_layer=self.n_layers if stop is None else stop,
            )
        if stop is not None:
            return resid, change
        logits = m.unembed(m.ln_final(resid[:, -1:]))[:, -1]
        cap = getattr(m.cfg, "output_logits_soft_cap", 0.0) or 0.0
        return (cap * torch.tanh(logits / cap) if cap > 0 else logits).float()

    @torch.no_grad()
    def _prefix(self, row: torch.Tensor, start: int) -> tuple | None:
        """State before layer ``start`` under one gate row; None when there is nothing to share."""
        return self._forward(row[None], stop=start) if start else None

    @torch.no_grad()
    def values(self, gates: torch.Tensor, metric: Callable, chunk: int = 16) -> torch.Tensor:
        """``metric`` maps logits [b, vocab] to [b, ...]; returned for every row of ``gates``.
        Equal rows run once, and rows that leave the typical row late run together."""
        rows, back = torch.unique(gates.float(), dim=0, return_inverse=True)
        typical = rows.median(0).values
        first = torch.where(rows != typical, self.layer_of, self.n_layers - 1).amin(1)
        order = first.argsort(descending=True, stable=True)
        out = []
        for ix in order.split(chunk):
            start = int(first[ix].min())
            pre = self._prefix(typical, start)
            out.append(metric(self._forward(rows[ix], start=start, prefix=pre)))
        return torch.cat(out)[order.argsort()][back]

    def gradient(
        self, gate: torch.Tensor, metric: Callable, chunk: int = 4, start: int = 0
    ) -> torch.Tensor:
        """d metric / d gate at one gate vector [n] or at each row of [B, n]; same shape. With
        ``start``, the rows must agree on the layers before it, whose gradient is left at 0."""
        out, all_rows = [], gate.detach().float().reshape(-1, self.n)
        pre = self._prefix(all_rows[0], start)
        for rows in all_rows.split(chunk):
            with torch.enable_grad():
                g = rows.clone().requires_grad_(True)
                logits = self._forward(g, start=start, prefix=pre)
                out += torch.autograd.grad(metric(logits).sum(), g)
        return torch.cat(out).reshape(gate.shape)

    def unit_gradient(
        self,
        metric: Callable,
        embed: torch.Tensor | None = None,
        drop: torch.Tensor | None = None,
        chunk: int = 4,
    ) -> torch.Tensor:
        """d metric / d activation [B, n] with nothing ablated, one row per row of ``embed``
        or ``drop`` (one row, the clean run, when both are None)."""
        B = next((len(x) for x in (embed, drop) if x is not None), 1)
        out = []
        for s in range(0, B, chunk):
            e, k = (x if x is None else x[s : s + chunk] for x in (embed, drop))
            with torch.enable_grad():
                a = torch.zeros(min(chunk, B - s), self.n, requires_grad=True)
                logits = self._forward(add=a, embed=e, drop=k)
                out += torch.autograd.grad(metric(logits).sum(), a)
        return torch.cat(out)


def path_gradient(gates: Gates, metric: Callable, steps: int) -> torch.Tensor:
    """Gradient averaged over the joint path g = t * 1, t in (0, 1), midpoint rule. Its sum over
    features tends to metric(clean) - metric(all candidates zeroed) as ``steps`` grows."""
    ts = (torch.arange(steps) + 0.5) / steps
    return gates.gradient(ts[:, None].expand(-1, gates.n), metric).mean(0)


def layer_path_gradient(gates: Gates, metric: Callable, steps: int) -> torch.Tensor:
    """Per-layer integrated gradients (Marks et al.): the gates of one layer go from base to
    clean together while every other layer stays clean; [n]."""
    ts = (torch.arange(steps) + 0.5) / steps
    out = torch.zeros(gates.n)
    for layer, g in gates.layers.items():
        rows = torch.ones(steps, gates.n)
        rows[:, g["idx"]] = ts[:, None]
        out[g["idx"]] = gates.gradient(rows, metric, start=layer).mean(0)[g["idx"]]
    return out


@torch.no_grad()
def activations_at(
    model, prompt, feats: Sequence[Feature], embed: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation of each (layer, pos, feature) and the token embeddings [pos, d], clean or with
    ``embed`` [pos, d] in their place. Special positions count as 0, as in circuit-tracer."""
    tokens = model.ensure_tokenized(prompt).reshape(1, -1)
    names = {f"blocks.{l}.{model.feature_input_hook}" for l in {f[0] for f in feats}}
    names.add("hook_embed")
    swap = [] if embed is None else [("hook_embed", lambda x, hook: embed[None].to(x.dtype))]
    with model.hooks(fwd_hooks=swap):
        _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
    out = torch.zeros(len(feats))
    for layer in {f[0] for f in feats}:
        x = cache[f"blocks.{layer}.{model.feature_input_hook}"].float()
        acts = model.transcoders.encode_layer(x, layer)[0]
        acts[model.zero_positions] = 0
        idx = [i for i, f in enumerate(feats) if f[0] == layer]
        out[idx] = acts[[feats[i][1] for i in idx], [feats[i][2] for i in idx]].float()
    return out, cache["hook_embed"][0].float()


def _encoder(transcoders, layer: int, ids: torch.Tensor) -> tuple | None:
    """(weights, bias, threshold) of these features, activation = pre * (pre > threshold); None
    when the activation function is not of that form."""
    one = getattr(transcoders, "transcoders", None)
    if one is None:  # cross-layer: one tensor for all layers
        w, b = transcoders._get_encoder_weights(layer), transcoders.b_enc[layer]
        act = transcoders.activation_function
        threshold = act.threshold[layer] if hasattr(act, "threshold") else None
    else:
        w, b, act = one[layer].W_enc, one[layer].b_enc, one[layer].activation_function
        threshold = getattr(act, "threshold", None)
    if threshold is not None:
        threshold = threshold.detach().float().reshape(-1)
        threshold = threshold.expand(len(b))[ids]
    elif act is torch.nn.functional.relu:
        threshold = torch.zeros(len(ids))
    else:
        return None
    return w[ids].detach().float(), b[ids].detach().float(), threshold


def _bind(fn, layer):
    def hook(x, hook):
        return fn(x, hook, layer)

    return hook
