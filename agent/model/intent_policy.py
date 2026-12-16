"""
Intent policy: images + state -> a chunk of discrete operator-intent labels (the intent[arg]
labels of scripts/intent_dataset.py, executed by robot/intents.py's prototypes) and the
end-of-phase (done) signal, for one phase (pickup or insert).

Training:   label_logits, done_logits = policy(conditions)
            (+ aux = policy(conditions, with_aux=True)[2] with aux_dim: the future target displacement)
Inference:  label_probs, done_prob = policy.predict(conditions)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.model.modules import StateHistoryEncoder
from agent.model.networks import get_resnet, replace_bn_with_gn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def random_shift(x, pad):
    """DrQ random shift: replicate-pad by `pad` px and crop back at a random offset, per image. x: (N, C, H, W)."""
    n, _, h, w = x.shape
    x = F.pad(x, (pad,) * 4, mode='replicate')
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base = torch.cat([ar, ar.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device, dtype=x.dtype) * 2.0 / (h + 2 * pad)
    return F.grid_sample(x, base + shift, padding_mode='zeros', align_corners=False)


class IntentPolicy(nn.Module):
    """
    ResNet18 (GroupNorm) features of the last img_horizon images + an embedding of the last
    state_horizon normalized states -> an MLP -> per step of the chunk: logits over label_names, and a
    done logit. State min-max normalization stats are buffers (saved with the weights).

    img_horizon / state_horizon default to obs_horizon (checkpoints from before they were split);
    obs_horizon becomes the larger of the two: the frames (1 / framerate apart) a caller passes.
    state_enc 'flat': an MLP over the flattened state history; 'conv': StateHistoryEncoder.
    """

    def __init__(self, label_names, intent_names, state_dim, obs_fields, obs_horizon=1, chunk=16,
                 hidden=512, state_hidden=256, dropout=0.1, shift_pad=8, pretrained=True,
                 framerate=20.0, phase=None, ignore_labels=('scripted',), aux_dim=0, img_norm='imagenet',
                 img_horizon=None, state_horizon=None, state_enc='flat'):
        super().__init__()
        img_horizon = obs_horizon if img_horizon is None else img_horizon
        state_horizon = obs_horizon if state_horizon is None else state_horizon
        obs_horizon = max(img_horizon, state_horizon)
        self.config = dict(label_names=list(label_names), intent_names=list(intent_names), state_dim=state_dim,
                           obs_fields=list(obs_fields), obs_horizon=obs_horizon, chunk=chunk, hidden=hidden,
                           state_hidden=state_hidden, dropout=dropout, shift_pad=shift_pad, pretrained=pretrained,
                           framerate=float(framerate), phase=phase, ignore_labels=list(ignore_labels),
                           aux_dim=aux_dim, img_norm=img_norm, img_horizon=img_horizon,
                           state_horizon=state_horizon, state_enc=state_enc)
        self.label_names = list(label_names)
        self.n_labels = len(label_names)
        self.obs_horizon, self.chunk, self.shift_pad = obs_horizon, chunk, shift_pad
        self.img_horizon, self.state_horizon = img_horizon, state_horizon
        # label index -> intent index (the label up to its '[')
        intent_of = [list(intent_names).index(lab.split('[')[0]) for lab in label_names]
        self.register_buffer('intent_of_label', torch.tensor(intent_of))
        self.ignore = [self.label_names.index(k) for k in ignore_labels if k in self.label_names]

        self.vision = replace_bn_with_gn(get_resnet('resnet18', weights='IMAGENET1K_V1' if pretrained else None))
        assert state_enc in ('flat', 'conv'), state_enc
        if state_enc == 'flat':
            self.state_mlp = nn.Sequential(nn.Linear(state_dim * state_horizon, state_hidden), nn.Mish(),
                                           nn.Linear(state_hidden, state_hidden))
        else:
            self.state_mlp = StateHistoryEncoder(state_dim, state_horizon, state_hidden)
        self.state_enc = state_enc
        self.feat_dim = feat_dim = 512 * img_horizon + state_hidden
        self.head = nn.Sequential(nn.Linear(feat_dim, hidden), nn.Mish(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.Mish(), nn.Dropout(dropout),
                                  nn.Linear(hidden, chunk * (self.n_labels + 1)))
        # auxiliary training target only (unused at inference): aux_dim values per chunk step, e.g. the
        # normalized displacement of the controller target, so the shared features must encode geometry
        self.aux_dim = aux_dim
        if aux_dim:
            self.aux_head = nn.Sequential(nn.Linear(feat_dim, hidden), nn.Mish(), nn.Linear(hidden, chunk * aux_dim))
        self.register_buffer('state_min', -torch.ones(state_dim))
        self.register_buffer('state_max', torch.ones(state_dim))
        # img_norm 'none': images go in as [0, 1], as DiffusionPolicy's ResNet takes them (load_vision_from)
        assert img_norm in ('imagenet', 'none'), img_norm
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if img_norm == 'imagenet' else ((0., 0., 0.), (1., 1., 1.))
        self.register_buffer('img_mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor(std).view(1, 3, 1, 1))

    @classmethod
    def from_checkpoint(cls, ckpt_path, device='cpu'):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy = cls(**{**ckpt['config'], 'pretrained': False})     # weights come from the checkpoint
        policy.load_state_dict(ckpt['model_state_dict'])
        return policy.to(device)

    def load_vision_from(self, diffusion_ckpt):
        """Copy a DiffusionPolicy's ResNet ('resnet' encoder: the same ResNet18 with GroupNorm) into self.vision.
        It was trained on [0, 1] images: build this policy with img_norm='none'."""
        assert self.config['img_norm'] == 'none', 'the diffusion encoder takes unnormalized images: img_norm="none"'
        sd = torch.load(diffusion_ckpt, map_location='cpu', weights_only=False)['model_state_dict']
        pre = 'nets.vision_encoder.'
        self.vision.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})

    def set_norm_stats(self, lo, hi):
        self.state_min.copy_(torch.as_tensor(lo, dtype=torch.float32))
        self.state_max.copy_(torch.as_tensor(hi, dtype=torch.float32))

    def normalize_states(self, s):
        rng = (self.state_max - self.state_min).clamp_min(1e-8)       # constant fields (e.g. K in pickup) -> -1
        return 2 * (s - self.state_min) / rng - 1

    @staticmethod
    def _history(x, horizon):
        """(B, T, ...) -> (B, horizon, ...): the latest steps, repeating the oldest if T is short."""
        x = x[:, -horizon:]
        if x.shape[1] < horizon:
            x = torch.cat([x[:, :1].expand(-1, horizon - x.shape[1], *x.shape[2:]), x], dim=1)
        return x

    def encode(self, conditions):
        """Observation features (B, feat_dim): ResNet features of the last img_horizon images and the
        state history embedding. conditions['rgb'] may hold fewer frames than 'state' (only the last
        img_horizon are used)."""
        imgs = self._history(conditions['rgb'].float(), self.img_horizon)
        b, t = imgs.shape[:2]
        x = imgs.flatten(end_dim=1)
        if self.training and self.shift_pad > 0:
            x = random_shift(x, self.shift_pad)
        feat = self.vision((x - self.img_mean) / self.img_std).reshape(b, t * 512)
        s = self.normalize_states(self._history(conditions['state'].float(), self.state_horizon))
        return torch.cat([feat, self.state_mlp(s.flatten(start_dim=1) if self.state_enc == 'flat' else s)], dim=-1)

    def forward(self, conditions, with_aux=False):
        """conditions: {'rgb': (B, T', 3, H, W) in [0, 1], 'state': (B, T, state_dim) raw}.
        Returns label logits (B, chunk, n_labels) and done logits (B, chunk); with_aux, also the
        auxiliary head's (B, chunk, aux_dim)."""
        h = self.encode(conditions)
        b = h.shape[0]
        out = self.head(h).reshape(b, self.chunk, self.n_labels + 1)
        if with_aux:
            return out[..., :-1], out[..., -1], self.aux_head(h).reshape(b, self.chunk, self.aux_dim)
        return out[..., :-1], out[..., -1]

    @torch.no_grad()
    def predict(self, conditions):
        """Label probabilities (B, chunk, n_labels), ignored labels (scripted) zeroed, and done probability (B, chunk)."""
        logits, done = self(conditions)
        logits[..., self.ignore] = -torch.inf
        return logits.softmax(-1), done.sigmoid()
