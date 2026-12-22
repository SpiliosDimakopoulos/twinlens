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
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

Feature = tuple[int, int, int]  # (layer, pos, feature_idx)


class Gates:
    def __init__(self, model, prompt, feats: Sequence[Feature], base: torch.Tensor | None = None):
        self.model = model
        self.tokens = model.ensure_tokenized(prompt).reshape(1, -1)
        self.n_pos = self.tokens.shape[1]
        self.n = len(feats)
        self.n_layers = model.cfg.n_layers
        self.hook_in = model.feature_input_hook
        self.hook_out = model.feature_output_hook.removesuffix(".hook_out_grad")
        base = torch.zeros(self.n) if base is None else base.detach().float()
        self.layers = {}
        for layer in sorted({f[0] for f in feats}):
            idx = [i for i, f in enumerate(feats) if f[0] == layer]
            ids = torch.tensor([feats[i][2] for i in idx])
            dec = model.transcoders._get_decoder_vectors(layer, ids).detach().float()
            pos = torch.tensor([feats[i][1] for i in idx])
            self.layers[layer] = {
                "idx": torch.tensor(idx),
                "pos": pos,
                "feat": ids,
                "base": base[torch.tensor(idx)],
                "dec": dec if dec.ndim == 3 else dec[:, None, :],  # [n, n_out_layers, d]
                "onehot": torch.nn.functional.one_hot(pos, self.n_pos).float(),
            }

    def _forward(
        self,
        gates: torch.Tensor | None = None,
        add: torch.Tensor | None = None,
        embed: torch.Tensor | None = None,
        drop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Last-position logits [B, vocab]. ``gates`` or ``add`` ([B, n]): scale the features
        towards base, or add that much activation to each. ``embed`` [B, pos, d] replaces the
        token embeddings. ``drop`` [B]: the layer whose own attention and MLP outputs pass no
        gradient in that row (AtP* GradDrop); values are unchanged."""
        m = self.model
        B = (gates if gates is not None else add).shape[0]
        pending: dict[int, list[torch.Tensor]] = {}

        def at_input(x, hook, layer):
            g = self.layers[layer]
            if add is not None:
                d = add[:, g["idx"]]
            else:
                gate = gates[:, g["idx"]]
                if not gate.requires_grad and bool((gate == 1).all()):
                    return x
                acts = m.transcoders.encode_layer(x.float(), layer)
                d = (1 - gate) * (g["base"] - acts[:, g["pos"], g["feat"]])
            w = (d[:, :, None] * g["onehot"][None]).transpose(1, 2)  # [B, pos, n]
            n, n_out, dm = g["dec"].shape
            write = (w @ g["dec"].reshape(n, n_out * dm)).reshape(B, self.n_pos, n_out, dm)
            for j in range(n_out):
                pending.setdefault(layer + j, []).append(write[:, :, j])
            return x

        def cut(x, hook, layer):
            return torch.where((drop == layer)[:, None, None], x.detach(), x)

        def at_output(x, hook, layer):
            if drop is not None:  # before the feature writes, which keep their own gradient
                x = cut(x, hook, layer)
            for write in pending.get(layer, ()):
                x = x + write.to(x.dtype)
            return x

        hooks = [(f"blocks.{l}.{self.hook_in}", _bind(at_input, l)) for l in self.layers]
        hooks += [
            (f"blocks.{l}.{self.hook_out}", _bind(at_output, l)) for l in range(self.n_layers)
        ]
        if drop is not None:
            hooks += [(f"blocks.{l}.hook_attn_out", _bind(cut, l)) for l in range(self.n_layers)]
        if embed is not None:
            hooks.append(("hook_embed", lambda x, hook: embed.to(x.dtype)))
        with m.hooks(fwd_hooks=hooks):
            resid = m(self.tokens.expand(B, -1), stop_at_layer=self.n_layers)
        logits = m.unembed(m.ln_final(resid[:, -1:]))[:, -1]
        cap = getattr(m.cfg, "output_logits_soft_cap", 0.0) or 0.0
        return (cap * torch.tanh(logits / cap) if cap > 0 else logits).float()

    @torch.no_grad()
    def values(self, gates: torch.Tensor, metric: Callable, chunk: int = 16) -> torch.Tensor:
        """``metric`` maps logits [b, vocab] to [b, ...]; returned for every row of ``gates``."""
        return torch.cat([metric(self._forward(g)) for g in gates.float().split(chunk)])

    def gradient(self, gate: torch.Tensor, metric: Callable, chunk: int = 4) -> torch.Tensor:
        """d metric / d gate at one gate vector [n] or at each row of [B, n]; same shape."""
        out = []
        for rows in gate.detach().float().reshape(-1, self.n).split(chunk):
            with torch.enable_grad():
                g = rows.clone().requires_grad_(True)
                out += torch.autograd.grad(metric(self._forward(g)).sum(), g)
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
    for g in gates.layers.values():
        rows = torch.ones(steps, gates.n)
        rows[:, g["idx"]] = ts[:, None]
        out[g["idx"]] = gates.gradient(rows, metric).mean(0)[g["idx"]]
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


def _bind(fn, layer):
    def hook(x, hook):
        return fn(x, hook, layer)

    return hook
