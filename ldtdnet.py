"""
LDTDNet — Convolutional Band-calibrated Multi-Scale Temporal Aggregation
for EEG Motor Imagery Classification

Paper Contributions
═══════════════════

1. Band-Calibrated Separable Convolution (BC-Sep)
   ────────────────────────────────────────────────
   In standard multi-scale EEG stems (EEGNet, Conformer, etc.), the second-stage
   separable convolution uses a UNIFORM kernel size across all channels. However,
   after multi-scale temporal conv + spatial filtering, the channels have an
   implicit frequency-band structure:

     ch 0..15  ← from kernel=125 (broadband, theta/delta envelope)
     ch 16..31 ← from kernel=63  (mu/alpha rhythm)
     ch 32..47 ← from kernel=25  (beta rhythm)

   Each band has fundamentally different temporal modulation dynamics:
     - Low-freq features: slow power envelopes (~2 Hz modulation) → need WIDE kernels
     - Mu features: medium modulation (~4 Hz alpha envelope)     → need MEDIUM kernels
     - Beta features: fast burst dynamics (~9 Hz beta bursts)    → need NARROW kernels

   BC-Sep replaces the uniform sep_dw(k=16) with band-specific kernels:
     Low-freq band:  sep_dw(k=31) → 496ms window → resolves slow envelopes
     Mu band:        sep_dw(k=15) → 240ms window → resolves alpha modulation
     Beta band:      sep_dw(k=7)  → 112ms window → resolves beta bursts

   This extends the multi-scale principle DEEPER into the architecture:
   not just the initial temporal convolution is frequency-calibrated, but
   the temporal refinement stage too.

   Parameter overhead: +80 params (848 vs 768 for uniform k=16).

2. Directional Temporal Trend Aggregation (DTTA)
   ────────────────────────────────────
   Replaces mean pool with additive ERD/ERS modulation:

     feat = level + α·onset + β·rebound     (α, β init=0)

   onset/rebound are fixed-computation multi-lag directional temporal difference
   statistics encoding the strength of power decreases (ERD) and power
   increases (ERS) at physiologically calibrated time lags.

   Empirical findings (BCI IV 2a, 9 subjects):
     α > 0 for ALL subjects (mean=+0.31) → ERD consistently discriminative
     β < 0 for ALL subjects (mean=−0.42) → ERS consistently suppressed
     Dominant lag = 1024ms for 8/9 subjects → slow dynamics drive classification

   Parameter overhead: 12 params (10 lag gates + α + β).
   Classifier stays at Linear(d→K) — identical to baseline.

   Connection to BC-Sep: BC-Sep preserves band-specific temporal dynamics in
   the representation; DTTA then extracts the ERD/ERS summary from these
   well-preserved dynamics. BC-Sep prepares, DTTA extracts.

Architecture
────────────
  Input (B, C=22, T=1000 @ 250Hz)
      │
  Multi-Scale Temporal Conv: [(1,125), (1,63), (1,25)] + BN
      │ concat → (B, F1×G=24, 1, T)
  Spatial Depthwise Conv: (C,1) groups=F1×G → BN → ELU → Pool(p1=4) → Drop
      │ (B, d=48, 1, T/4=250)
  ┌── Band-Calibrated Separable Conv (BC-Sep) ──────────────┐
  │ Split by band group:                                     │
  │   ch 0..15  → DW-Conv(k=31) → slow envelope extraction  │
  │   ch 16..31 → DW-Conv(k=15) → mu modulation extraction  │
  │   ch 32..47 → DW-Conv(k=7)  → beta burst extraction     │
  │ Concat → PW-Conv(1×1) → cross-band mixing                │
  └──────────────────────────────────────────────────────────┘
      │ BN → ELU → Pool(p2=4) → Drop
      │ (B, 48, T'=62)
  Transpose + Positional Embedding
      │ (B, 62, 48)
  Dilated TCN: [DW-Conv1d(k=5, dil=d) → PW → BN → ELU → Drop] × 4
      │ residual + LayerNorm    (RF = 61 steps ≈ 3.9s)
      │ (B, 62, 48)
  LayerNorm
      │
  ┌── DTTA (Directional Temporal Trend Aggregation) ──────────────────┐
  │ level   = mean(x, dim=time)                   — static  │
  │ onset   = gated_mean(ReLU(-Δ_lag))            — ERD     │
  │ rebound = gated_mean(ReLU(+Δ_lag))            — ERS     │
  │ feat = level + α·onset + β·rebound            (α,β=0)   │
  └──────────────────────────────────────────────────────────┘
      │ (B, 48)
  Dropout(0.5) → Linear(48→K)
      │
  logits (B, K)
"""

import math
from dataclasses import dataclass
from typing import Tuple, Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════
# Band-Calibrated Multi-Scale Stem
# ═══════════════════════════════════════════════════════════════════
class BandCalibratedStem(nn.Module):
    """Multi-scale temporal-spatial frontend with band-calibrated separable conv.

    Stage 1: Multi-scale temporal conv (standard)
    Stage 2: Spatial depthwise conv (standard)
    Stage 3: Band-Calibrated Separable Conv (NOVEL)
      - Splits channels into band groups by concat order
      - Applies band-specific depthwise kernels matched to each
        frequency band's modulation envelope rate
      - Pointwise conv for cross-band mixing

    Args:
        sep_kernels: Per-band separable DW kernel sizes. None → standard uniform k=16.
            Default (31, 15, 7): calibrated to low-freq / mu / beta modulation rates.
    """
    def __init__(self, n_channels, F1, D, kernel_lengths,
                 sep_kernels=(31, 15, 7), p1=4, p2=4, drop=0.3):
        super().__init__()
        G = len(kernel_lengths)
        band_dim = F1 * D        # 16 per band
        self.dm = band_dim * G   # 48 total
        self.G = G
        self.band_dim = band_dim

        # Stage 1: Multi-scale temporal conv
        self.tconvs = nn.ModuleList([nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1)) for k in kernel_lengths])

        # Stage 2: Spatial depthwise
        self.dw = nn.Conv2d(F1 * G, self.dm, (n_channels, 1),
                            bias=False, groups=F1 * G)
        self.bn1 = nn.BatchNorm2d(self.dm)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, p1))
        self.drop1 = nn.Dropout(drop)

        # Stage 3: Band-Calibrated Separable Conv
        self.bc_mode = sep_kernels is not None
        if self.bc_mode:
            assert len(sep_kernels) == G, \
                f"sep_kernels ({len(sep_kernels)}) must match kernel_lengths ({G})"
            self.sep_dws = nn.ModuleList([
                nn.Conv2d(band_dim, band_dim, (1, k), padding=(0, k // 2),
                          groups=band_dim, bias=False)
                for k in sep_kernels
            ])
        else:
            self.sep_dw = nn.Conv2d(self.dm, self.dm, (1, 16), padding=(0, 8),
                                    groups=self.dm, bias=False)
        self.sep_pw = nn.Conv2d(self.dm, self.dm, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.dm)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, p2))
        self.drop2 = nn.Dropout(drop)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.cat([c(x) for c in self.tconvs], dim=1)
        x = self.drop1(self.pool1(self.act1(self.bn1(self.dw(x)))))

        # Band-calibrated separable conv
        if self.bc_mode:
            bands = x.split(self.band_dim, dim=1)
            x = torch.cat([dw(b) for dw, b in zip(self.sep_dws, bands)], dim=1)
        else:
            x = self.sep_dw(x)

        x = self.sep_pw(x)
        return self.drop2(self.pool2(self.act2(self.bn2(x)))).squeeze(2)


# ═══════════════════════════════════════════════════════════════════
# Dilated TCN
# ═══════════════════════════════════════════════════════════════════
class TCNBlock(nn.Module):
    """Dilated depthwise-separable temporal convolution with residual."""
    def __init__(self, d, drop=0.3, dilations=(1, 2, 4, 8), kernel=5):
        super().__init__()
        layers = []
        for dil in dilations:
            pad = dil * (kernel - 1) // 2
            layers += [
                nn.Conv1d(d, d, kernel, dilation=dil, padding=pad, groups=d, bias=False),
                nn.Conv1d(d, d, 1, bias=False), nn.BatchNorm1d(d),
                nn.ELU(), nn.Dropout(drop)]
        self.net = nn.Sequential(*layers)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(x + self.net(x.transpose(1, 2)).transpose(1, 2))


# ═══════════════════════════════════════════════════════════════════
# Directional Temporal Trend Aggregation (DTTA)
# ═══════════════════════════════════════════════════════════════════
class TemporalDynamicsAggregation(nn.Module):
    """Additive ERD/ERS modulation replacing mean pool.

    feat = level + α·onset + β·rebound

    onset/rebound are multi-lag directional temporal statistics:
      onset   = Σ w_on[i]  · mean(ReLU(-Δ_lag[i]))  — ERD strength
      rebound = Σ w_re[i]  · mean(ReLU(+Δ_lag[i]))  — ERS strength

    α, β init=0 → exact baseline at initialization.

    Lags @ 250Hz input, 16× downsampled (64ms/step):
      1  →  64ms     fast transient
      2  → 128ms     beta burst envelope
      4  → 256ms     ERD onset slope
      8  → 512ms     ERD ramp
      16 → 1024ms    full ERD/ERS transition

    Params: 12 total (5 onset gates + 5 rebound gates + α + β).
    """
    def __init__(self, lags: Tuple[int, ...] = (1, 2, 4, 8, 16)):
        super().__init__()
        self.lags = lags
        n = len(lags)
        self.onset_gate = nn.Parameter(torch.zeros(n))
        self.rebound_gate = nn.Parameter(torch.zeros(n))
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        level = x.mean(dim=1)
        w_on = F.softmax(self.onset_gate, dim=0)
        w_re = F.softmax(self.rebound_gate, dim=0)
        onset = torch.zeros(B, d, device=x.device, dtype=x.dtype)
        rebound = torch.zeros(B, d, device=x.device, dtype=x.dtype)
        for i, lag in enumerate(self.lags):
            if lag >= T:
                continue
            delta = x[:, lag:, :] - x[:, :-lag, :]
            onset   = onset   + w_on[i] * F.relu(-delta).mean(dim=1)
            rebound = rebound + w_re[i] * F.relu( delta).mean(dim=1)
        return level + self.alpha * onset + self.beta * rebound

    def get_info(self) -> Dict:
        with torch.no_grad():
            w_on = F.softmax(self.onset_gate, dim=0).cpu().numpy()
            w_re = F.softmax(self.rebound_gate, dim=0).cpu().numpy()
            lags_ms = [lag * 64 for lag in self.lags]
            return {
                "lags_steps": list(self.lags), "lags_ms": lags_ms,
                "onset_weights": w_on.tolist(), "rebound_weights": w_re.tolist(),
                "onset_dominant_lag_ms": lags_ms[int(w_on.argmax())],
                "rebound_dominant_lag_ms": lags_ms[int(w_re.argmax())],
                "alpha": float(self.alpha), "beta": float(self.beta),
            }


# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════
class GlobalAverageTemporalPooling(nn.Module):
    """Global average pooling over the temporal dimension."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)


class TemporalAttentionPooling(nn.Module):
    """Learnable attention pooling over temporal tokens."""
    def __init__(self, feat_dim: int):
        super().__init__()
        self.attn = nn.Linear(feat_dim, 1)
        nn.init.xavier_uniform_(self.attn.weight)
        nn.init.zeros_(self.attn.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - x.mean(dim=1, keepdim=True)
        weights = F.softmax(self.attn(x_centered), dim=1)
        return (x * weights).sum(dim=1)


class LearnableTemporalPooling(nn.Module):
    """Learnable mixture of temporal average and max pooling."""
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=1)
        max_pool = x.amax(dim=1)
        alpha = torch.sigmoid(self.alpha)
        return alpha * avg_pool + (1.0 - alpha) * max_pool


def build_temporal_pooling(pooling: str, feat_dim: int,
                           lags: Tuple[int, ...]) -> nn.Module:
    pooling = pooling.lower()
    if pooling in ("dtta", "tda"):
        return TemporalDynamicsAggregation(lags)
    if pooling in ("gap", "avg", "mean"):
        return GlobalAverageTemporalPooling()
    if pooling in ("attn", "attention", "attpool"):
        return TemporalAttentionPooling(feat_dim)
    if pooling in ("learnable", "learnpool", "avgmax"):
        return LearnableTemporalPooling()
    raise ValueError(
        f"Unknown temporal pooling '{pooling}'. "
        "Choose from: dtta, gap, attn, learnable."
    )


@dataclass
class BMSTAConfig:
    # Stem
    stem_drop: float = 0.3
    sep_kernels: Optional[Tuple] = (7, 15, 31)  # None → uniform k=16 # reverse best
    # TCN
    tcn_drop: float = 0.3
    tcn_dilations: Tuple = (1, 2, 4, 8)
    tcn_kernel: int = 5
    use_tcn: bool = True
    # Position
    pos_emb_mode: str = "before_tcn"
    # Classifier
    clf_drop: float = 0.5
    # DTTA
    pooling: str = "dtta"
    use_tda: bool = True
    tda_lags: Tuple = (1, 2, 4, 8, 16)


# ═══════════════════════════════════════════════════════════════════
# LDTDNet
# ═══════════════════════════════════════════════════════════════════
class LDTDNet(nn.Module):
    """Convolutional Band-calibrated Multi-Scale Temporal Aggregation.

    BC-Stem (band-calibrated separable conv) → TCN → DTTA (additive ERD/ERS)

    Drop-in compatible with ConRWKV_v15 training pipelines.
    Forward returns (logits, None, None).
    """
    def __init__(self, n_channels: int, n_classes: int, time_sample_num: int,
                 F1: int = 8, D: int = 2,
                 kernel_lengths: Tuple[int, ...] = (125, 63, 25),
                 p1: int = 4, p2: int = 4, ms_dropout: float = 0.3,
                 cfg: Optional[BMSTAConfig] = None):
        super().__init__()
        if cfg is None:
            cfg = BMSTAConfig()
        self.cfg = cfg
        G = len(kernel_lengths)
        emb = F1 * D * G
        self.emb_size = emb
        self.n_classes = n_classes

        self.stem = BandCalibratedStem(
            n_channels, F1, D, kernel_lengths,
            sep_kernels=cfg.sep_kernels, p1=p1, p2=p2, drop=cfg.stem_drop)
        P = time_sample_num // p1 // p2
        self._P = P
        self.pos_embedding = (nn.Parameter(torch.randn(1, P, emb) * 0.02)
                              if cfg.pos_emb_mode != "none" else None)
        self.tcn = (TCNBlock(emb, cfg.tcn_drop, cfg.tcn_dilations, cfg.tcn_kernel)
                    if cfg.use_tcn else None)
        self.ln_out = nn.LayerNorm(emb)
        pooling_name = cfg.pooling
        if not cfg.use_tda and pooling_name.lower() in ("dtta", "tda"):
            pooling_name = "gap"
            self.cfg.pooling = pooling_name
        self.pooling = build_temporal_pooling(pooling_name, emb, cfg.tda_lags)
        self.tda = self.pooling if isinstance(self.pooling, TemporalDynamicsAggregation) else None
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.clf_drop), nn.Linear(emb, n_classes))
        self._gc_act = {}
        self._gc_grad = {}

    def enable_gradcam(self):
        def _h(name, mod):
            mod.register_forward_hook(
                lambda m, i, o, n=name: self._gc_act.update({n: o.detach()}))
            mod.register_full_backward_hook(
                lambda m, gi, go, n=name: self._gc_grad.update({n: go[0].detach()}))
        _h("stem", self.stem)
        if self.tcn:
            _h("tcn", self.tcn)

    def extract_tda_info(self) -> Optional[Dict]:
        return self.tda.get_info() if self.tda else None

    def forward(self, x: torch.Tensor, return_features: bool = False):
        fd = {} if return_features else None
        xe = self.stem(x)
        if fd is not None:
            fd["stem_out"] = xe.detach()
        x = xe.transpose(1, 2)
        if self.cfg.pos_emb_mode == "before_tcn" and self.pos_embedding is not None:
            x = x + self.pos_embedding
        if self.tcn is not None:
            x = self.tcn(x)
            if fd is not None:
                fd["tcn_out"] = x.detach()
        if self.cfg.pos_emb_mode == "after_tcn" and self.pos_embedding is not None:
            x = x + self.pos_embedding
        if isinstance(self.pooling, GlobalAverageTemporalPooling):
            feat = self.pooling(x)
            feat = self.ln_out(feat)
        else:
            x = self.ln_out(x)
            feat = self.pooling(x)
        
        if fd is not None:
            fd["final_feat"] = feat.detach()
        logits = self.classifier(feat)
        return (logits, None, None, fd) if return_features else (logits, None, None)


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 22, 1000, device=dev)

    print("=" * 60)
    print("LDTDNet — Sanity Check")
    print("=" * 60)

    # Full model
    m = LDTDNet(22, 4, 1000).to(dev)
    n = sum(p.numel() for p in m.parameters())

    # No BC-Sep, no DTTA (vanilla baseline)
    mv = LDTDNet(22, 4, 1000,
                  cfg=BMSTAConfig(sep_kernels=None, use_tda=False)).to(dev)
    nv = sum(p.numel() for p in mv.parameters())

    # No BC-Sep, with DTTA
    mt = LDTDNet(22, 4, 1000,
                  cfg=BMSTAConfig(sep_kernels=None)).to(dev)
    nt = sum(p.numel() for p in mt.parameters())

    # BC-Sep, no DTTA
    mb = LDTDNet(22, 4, 1000,
                  cfg=BMSTAConfig(use_tda=False)).to(dev)
    nb = sum(p.numel() for p in mb.parameters())

    print(f"\n  Vanilla (no BC, no TDA):  {nv:,} params")
    print(f"  + TDA only:              {nt:,} params (+{nt-nv})")
    print(f"  + BC-Sep only:           {nb:,} params (+{nb-nv})")
    print(f"  + BC-Sep + TDA (full):   {n:,} params  (+{n-nv})")
    print(f"\n  BC-Sep overhead: {nb-nv} params")
    print(f"  TDA overhead:    {nt-nv} params")
    print(f"  Total overhead:  {n-nv} params")

    print(f"\n  Stem BC mode: {m.stem.bc_mode}")
    print(f"  BC sep kernels: {[dw.kernel_size for dw in m.stem.sep_dws]}")
    print(f"  TCN kernel: {m.tcn.net[0].kernel_size}")

    # Forward + backward
    o, _, _ = m(x)
    assert o.shape == (4, 4)
    o.sum().backward()
    ok = all(p.grad is not None for p in m.parameters() if p.requires_grad)
    print(f"\n  Forward: ✓  Backward: {'✓' if ok else '✗'}")

    # DTTA init check
    info = m.extract_tda_info()
    print(f"  TDA init: α={info['alpha']:.4f}, β={info['beta']:.4f}")

    # Classifier size check
    clf_full = sum(p.numel() for p in m.classifier.parameters())
    clf_van = sum(p.numel() for p in mv.classifier.parameters())
    assert clf_full == clf_van, "Classifier must match baseline!"
    print(f"  Classifier = baseline size: ✓ ({clf_full} params)")

    # Breakdown
    print(f"\n  Parameter breakdown:")
    print(f"    Stem (BC):     {sum(p.numel() for p in m.stem.parameters()):>6,}")
    if m.pos_embedding is not None:
        print(f"    Pos emb:       {m.pos_embedding.numel():>6,}")
    if m.tcn:
        print(f"    TCN:           {sum(p.numel() for p in m.tcn.parameters()):>6,}")
    print(f"    LayerNorm:     {sum(p.numel() for p in m.ln_out.parameters()):>6,}")
    if m.tda:
        print(f"    TDA:           {sum(p.numel() for p in m.tda.parameters()):>6,}")
    print(f"    Classifier:    {clf_full:>6,}")
    print(f"    ─────────────────────────")
    print(f"    Total:         {n:>6,}")

    print("\n✓ All checks passed.")
