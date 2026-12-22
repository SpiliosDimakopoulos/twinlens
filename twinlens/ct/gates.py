"""Feature gates on the real model: exact subset effects and their gradients from one forward pass.

Gate g_i scales candidate feature i's *live* activation: every output layer it writes to receives
(g_i - 1) * live_i * W_dec, added to the real MLP output; everything downstream is recomputed
with attention and LayerNorm live. g = 1 is the clean run and g_i = 0 is the zero ablation of
``fast.Intervener``, so v(S) (candidates outside S zeroed) is a 0/1 gate vector. Because the same
function is differentiable in g, its gradient at g = 1 is attribution patching (activation times
gradient), and gradients at other gates are first-order marginals in that context.

Use inside ``audit.real_model(model)``: the replacement model's permanent hooks detach the MLP
path and the norms, which would make the gradients those of the graph, not of the model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

Feature = tuple[int, int, int]  # (layer, pos, feature_idx)


class Gates:
    def __init__(self, model, prompt, feats: Sequence[Feature]):
        self.model = model
        self.tokens = model.ensure_tokenized(prompt).reshape(1, -1)
        self.n_pos = self.tokens.shape[1]
        self.n = len(feats)
        self.n_layers = model.cfg.n_layers
        self.hook_in = model.feature_input_hook
        self.hook_out = model.feature_output_hook.removesuffix(".hook_out_grad")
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
                "dec": dec if dec.ndim == 3 else dec[:, None, :],  # [n, n_out_layers, d]
                "onehot": torch.nn.functional.one_hot(pos, self.n_pos).float(),
            }

    def _forward(self, gates: torch.Tensor) -> torch.Tensor:
        m, B = self.model, gates.shape[0]
        pending: dict[int, list[torch.Tensor]] = {}

        def at_input(x, hook, layer):
            g = self.layers[layer]
            gate = gates[:, g["idx"]]
            if not gate.requires_grad and bool((gate == 1).all()):
                return x
            acts = m.transcoders.encode_layer(x.float(), layer)
            d = (gate - 1) * acts[:, g["pos"], g["feat"]]
            w = (d[:, :, None] * g["onehot"][None]).transpose(1, 2)  # [B, pos, n]
            n, n_out, dm = g["dec"].shape
            add = (w @ g["dec"].reshape(n, n_out * dm)).reshape(B, self.n_pos, n_out, dm)
            for j in range(n_out):
                pending.setdefault(layer + j, []).append(add[:, :, j])
            return x

        def at_output(x, hook, layer):
            for add in pending.get(layer, ()):
                x = x + add.to(x.dtype)
            return x

        hooks = [(f"blocks.{l}.{self.hook_in}", _bind(at_input, l)) for l in self.layers]
        hooks += [
            (f"blocks.{l}.{self.hook_out}", _bind(at_output, l)) for l in range(self.n_layers)
        ]
        with m.hooks(fwd_hooks=hooks):
            resid = m(self.tokens.expand(B, -1), stop_at_layer=self.n_layers)
        logits = m.unembed(m.ln_final(resid[:, -1:]))[:, -1]
        cap = getattr(m.cfg, "output_logits_soft_cap", 0.0) or 0.0
        return (cap * torch.tanh(logits / cap) if cap > 0 else logits).float()

    @torch.no_grad()
    def values(self, gates: torch.Tensor, metric: Callable, chunk: int = 16) -> torch.Tensor:
        """``metric`` maps logits [b, vocab] to [b, ...]; returned for every row of ``gates``."""
        return torch.cat([metric(self._forward(g)) for g in gates.float().split(chunk)])

    def gradient(self, gate: torch.Tensor, metric: Callable) -> torch.Tensor:
        """d metric / d gate [n] at one gate vector; ``metric`` must return [1]."""
        with torch.enable_grad():
            g = gate.detach().float().reshape(1, -1).clone().requires_grad_(True)
            (out,) = torch.autograd.grad(metric(self._forward(g)).sum(), g)
        return out[0]


def path_gradient(gates: Gates, metric: Callable, steps: int) -> torch.Tensor:
    """Gradient averaged over the joint path g = t * 1, t in (0, 1), midpoint rule. Its sum over
    features tends to metric(clean) - metric(all candidates zeroed) as ``steps`` grows."""
    ts = (torch.arange(steps) + 0.5) / steps
    return torch.stack([gates.gradient(torch.full((gates.n,), float(t)), metric) for t in ts]).mean(
        0
    )


def _bind(fn, layer):
    def hook(x, hook):
        return fn(x, hook, layer)

    return hook
