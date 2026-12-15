"""
Label-sequence sampler: images + state (+ the labels already queued for execution) -> a SAMPLE of the next chunk of
intent[arg] labels, instead of IntentPolicy's per-step marginals. A classifier can only return the average over
what the observation cannot tell apart (a tap vs the short pause after it); a sampler commits to one plausible
sequence, and conditioning on the queued labels keeps consecutive samples consistent (a tap keeps going, a wait
keeps waiting) so the rhythm is not resampled at every step.

Formulation: masked (absorbing-state) discrete diffusion over the chunk's label tokens (MDLM, Sahoo et al. 2024;
MD4, Shi et al. 2024) -- the categorical counterpart of DiffusionPolicy's Gaussian DDPM. Gaussian noise + clip_sample
+ rounding back to a label is built for continuous pixels; here the forward process replaces each token by MASK
with probability t (alpha_t = 1 - t), the denoiser predicts the clean label of every masked token from the
unmasked ones and the observation, and the training loss is the exact continuous-time ELBO

    NELBO = E_t [ 1/t * sum_{masked i} -log p(x_i | x_t, obs) ]

(the 1/t is alpha'_t / (1 - alpha_t) for the linear schedule). Unmasked tokens are copied, not predicted (SUBS
parameterization), so conditioning on a prefix is exact: queued tokens are simply never masked. Training draws a
random prefix length (0 .. prefix_max, 0 with probability prefix_drop) whose tokens stay unmasked, so the same model
samples with or without queued labels. The denoiser does not take t: the number of masks already tells it.

Sampling (ancestral, exact for this process): start fully masked except the prefix; going from t to s < t, every
masked token is revealed with probability (t - s) / t, drawn from the denoiser's categorical. `marginals` is one pass
with every non-prefix token masked: P(x_i | obs, prefix) per step, IntentPolicy.predict's quantity, for
expected-value execution or comparison with the classifiers.

Inherits IntentPolicy's ResNet18 + state MLP encoder, image / state normalization, load_vision_from and
from_checkpoint; replaces its MLP label head with a small bidirectional transformer over [obs token, chunk tokens].
The done signal stays a direct per-step head on the observation features.

Training:   nelbo, done_bce = policy.loss(conditions, labels)
Inference:  labels, done_prob = policy.sample(conditions, prefix=queued)      # (B, chunk) label indices
            probs, done_prob = policy.marginals(conditions, prefix=queued)    # (B, chunk, n_labels)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.model.intent_policy import IntentPolicy, random_shift


class LabelSamplerPolicy(IntentPolicy):
    def __init__(self, label_names, intent_names, state_dim, obs_fields, obs_horizon=1, chunk=16,
                 hidden=512, state_hidden=256, dropout=0.1, shift_pad=8, pretrained=True,
                 framerate=20.0, phase=None, ignore_labels=('scripted',), aux_dim=0, img_norm='imagenet',
                 d_model=256, n_layers=4, n_heads=4, prefix_max=8, prefix_drop=0.3):
        assert aux_dim == 0, 'the sampler has no auxiliary head'
        super().__init__(label_names, intent_names, state_dim, obs_fields, obs_horizon=obs_horizon, chunk=chunk,
                         hidden=hidden, state_hidden=state_hidden, dropout=dropout, shift_pad=shift_pad,
                         pretrained=pretrained, framerate=framerate, phase=phase, ignore_labels=ignore_labels,
                         aux_dim=0, img_norm=img_norm)
        del self.head                                       # IntentPolicy's marginal head: replaced below
        self.config.update(d_model=d_model, n_layers=n_layers, n_heads=n_heads, prefix_max=prefix_max,
                           prefix_drop=prefix_drop)
        self.prefix_max, self.prefix_drop = prefix_max, prefix_drop
        self.mask_id = self.n_labels                        # token index of MASK
        feat_dim = 512 * obs_horizon + state_hidden
        self.cond_proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.Mish(), nn.Linear(d_model, d_model))
        self.tok = nn.Embedding(self.n_labels + 1, d_model)
        self.pos = nn.Parameter(torch.zeros(chunk + 1, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.denoiser = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_labels))
        self.done_head = nn.Sequential(nn.Linear(feat_dim, hidden), nn.Mish(), nn.Dropout(dropout),
                                       nn.Linear(hidden, chunk))
        self.register_buffer('ignore_mask', torch.zeros(self.n_labels, dtype=torch.bool))
        self.ignore_mask[self.ignore] = True

    # ------------------------------------------------------------------ networks
    def encode(self, conditions):
        """Observation features (B, 512 * obs_horizon + state_hidden), as IntentPolicy.forward builds them."""
        imgs = self._history(conditions['rgb'].float())
        b, t = imgs.shape[:2]
        x = imgs.flatten(end_dim=1)
        if self.training and self.shift_pad > 0:
            x = random_shift(x, self.shift_pad)
        feat = self.vision((x - self.img_mean) / self.img_std).reshape(b, t * 512)
        s = self.normalize_states(self._history(conditions['state'].float())).flatten(start_dim=1)
        return torch.cat([feat, self.state_mlp(s)], dim=-1)

    def denoise(self, h, x):
        """h (B, feat_dim), x (B, chunk) tokens (label index or mask_id) -> clean-label logits (B, chunk, n_labels).
        Ignored labels (scripted) get -inf: never predicted, never sampled."""
        z = torch.cat([self.cond_proj(h)[:, None], self.tok(x)], dim=1) + self.pos
        logits = self.out(self.denoiser(z)[:, 1:])
        return logits.masked_fill(self.ignore_mask, -torch.inf)

    def forward(self, conditions, x=None):
        """(label logits given tokens x -- all masked if None, done logits); the IntentPolicy call shape."""
        h = self.encode(conditions)
        if x is None:
            x = torch.full((h.shape[0], self.chunk), self.mask_id, device=h.device)
        return self.denoise(h, x), self.done_head(h)

    # ------------------------------------------------------------------ training
    def corrupt(self, labels, t, prefix_len):
        """Mask each token with probability t (B,), never the first prefix_len (B,) tokens. Returns (x_t, masked)."""
        b, L = labels.shape
        pos = torch.arange(L, device=labels.device)
        masked = (torch.rand(b, L, device=labels.device) < t[:, None]) & (pos >= prefix_len[:, None])
        return torch.where(masked, torch.full_like(labels, self.mask_id), labels), masked

    def draw_prefix(self, b, device):
        k = torch.randint(0, self.prefix_max + 1, (b,), device=device)
        return torch.where(torch.rand(b, device=device) < self.prefix_drop, torch.zeros_like(k), k)

    def loss(self, conditions, labels, done=None, t=None, prefix_len=None, eps=1e-3):
        """
        Continuous-time NELBO per token (labels (B, chunk); ignored-label targets and the prefix excluded) and the
        done BCE (if done is given). t: (B,) mask rates, default stratified uniform on [eps, 1] (lower variance than
        iid); prefix_len: (B,) default draw_prefix.
        """
        b, L = labels.shape
        dev = labels.device
        if t is None:
            t = ((torch.rand(1, device=dev) + torch.arange(b, device=dev) / b) % 1) * (1 - eps) + eps
        if prefix_len is None:
            prefix_len = self.draw_prefix(b, dev) if self.training else torch.zeros(b, dtype=torch.long, device=dev)
        x, masked = self.corrupt(labels, t, prefix_len)
        h = self.encode(conditions)
        logits = self.denoise(h, x)
        ign = self.ignore_mask[labels]
        valid = masked & ~ign
        tgt = torch.where(ign, torch.full_like(labels, int(torch.argmin(self.ignore_mask.int()))), labels)  # their logit is -inf
        ce = F.cross_entropy(logits.flatten(end_dim=1), tgt.flatten(), reduction='none').reshape(b, L)
        ce = torch.where(valid, ce, 0.)
        gen = ~ign & (torch.arange(L, device=dev) >= prefix_len[:, None])     # tokens generated, not given
        nelbo = (ce.sum(1) / t).sum() / gen.sum().clamp_min(1)
        bce = torch.zeros((), device=dev) if done is None else F.binary_cross_entropy_with_logits(self.done_head(h), done.float())
        return nelbo, bce

    # ------------------------------------------------------------------ inference
    def _start(self, h, prefix):
        x = torch.full((h.shape[0], self.chunk), self.mask_id, device=h.device)
        if prefix is not None and prefix.shape[1]:
            k = min(prefix.shape[1], self.chunk)
            x[:, :k] = prefix[:, :k]
        return x

    @torch.no_grad()
    def marginals(self, conditions, prefix=None):
        """P(x_i | obs, prefix) per chunk step (B, chunk, n_labels) -- the prefix steps one-hot -- and the done
        probability (B, chunk)."""
        h = self.encode(conditions)
        x = self._start(h, prefix)
        p = self.denoise(h, x).softmax(-1)
        given = x != self.mask_id
        p = torch.where(given[..., None], F.one_hot(x.clamp_max(self.n_labels - 1), self.n_labels).float(), p)
        return p, self.done_head(h).sigmoid()

    @torch.no_grad()
    def sample(self, conditions, prefix=None, steps=None, temperature=1.0, n_samples=1, generator=None, allowed=None):
        """
        Ancestral sampling of a label chunk. prefix: (B, k) queued label indices kept as given (k <= chunk; may be
        None or empty). steps: reveal steps (default chunk). n_samples > 1 returns (B, n_samples, chunk).
        allowed: (B, n_labels) or (n_labels,) bool, the labels that may be drawn (e.g. those of the executor's
        current mode and later ones); the prefix is kept as given either way.
        Returns (labels (B[, n], chunk) long, done probability (B, chunk)).
        """
        h = self.encode(conditions)
        done = self.done_head(h).sigmoid()
        b = h.shape[0]
        if n_samples > 1:
            h = h.repeat_interleave(n_samples, 0)
            prefix = None if prefix is None else prefix.repeat_interleave(n_samples, 0)
        x = self._start(h, prefix)
        ban = None
        if allowed is not None:
            ban = ~torch.as_tensor(allowed, dtype=torch.bool, device=h.device).expand(b, -1)
            ban = ban.repeat_interleave(n_samples, 0)[:, None] if n_samples > 1 else ban[:, None]
        steps = steps or self.chunk
        ts = torch.linspace(1, 0, steps + 1, device=h.device)
        for j in range(steps):
            masked = x == self.mask_id
            if not masked.any():
                break
            t, s = ts[j], ts[j + 1]
            reveal = masked & (torch.rand(x.shape, device=x.device, generator=generator) < (t - s) / t)
            if not reveal.any():
                continue                     # nothing to reveal at this step: the denoiser's output is not needed
            logits = self.denoise(h, x)
            if ban is not None:
                logits = logits.masked_fill(ban, -torch.inf)
            probs = (logits / temperature).softmax(-1)
            draw = torch.multinomial(probs.flatten(end_dim=1), 1, generator=generator).reshape(x.shape)
            x = torch.where(reveal, draw, x)
        if n_samples > 1:
            x = x.reshape(b, n_samples, self.chunk)
        return x, done
