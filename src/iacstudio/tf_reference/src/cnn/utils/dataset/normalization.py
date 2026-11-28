import numpy as np

"""
Example default settings
ACDC (MRI cine): ZScoreForeground(clip_low=0.5, clip_high=99.5, clamp=(-5, 5))
BraTS (MRI, 4 modalities): MultiChannelPerModality(ZScoreForeground(clip_low=0.5, clip_high=99.5, clamp=(-5, 5)))
KiTS (CT): CTWindowZScore(window=(-200, 300), do_zscore=True)
AMOS (mainly CT): CTWindowZScore(window=(-175, 250))
"""

class Normalizer:
    def __call__(self, vol: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ZScoreForeground(Normalizer):
    def __init__(self, clipping=False, clip_low=0.5, clip_high=99.5, clamp=(-5, 5)):
        self.clipping, self.clip_low, self.clip_high, self.clamp = clipping, clip_low, clip_high, clamp

    def __call__(self, vol):
        mask = vol > 0
        if not np.any(mask): return np.zeros_like(vol, dtype=np.float32)
        if self.clipping:
            vmin = np.percentile(vol[mask], self.clip_low)
            vmax = np.percentile(vol[mask], self.clip_high)
            vol = np.clip(vol, vmin, vmax)
        m, s = vol[mask].mean(), vol[mask].std() + 1e-8
        vol = (vol - m) / s
        vol[~mask] = 0.0
        if self.clamp: np.clip(vol, self.clamp[0], self.clamp[1], out=vol)
        return vol.astype(np.float32)


class CTWindowZScore(Normalizer):
    def __init__(self, window=(-200, 300), do_zscore=True):
        self.window, self.do_zscore = window, do_zscore

    def __call__(self, vol):
        lo, hi = self.window
        vol = np.clip(vol, lo, hi)
        if self.do_zscore:
            m, s = vol.mean(), vol.std() + 1e-8
            vol = (vol - m) / s
        return vol.astype(np.float32)


class MultiChannelPerModality(Normalizer):
    """np.ndarray [H,W,S,C] -> z-score per channel (e.g. BraTS: T1,T1ce,T2,FLAIR)."""
    def __init__(self, base=ZScoreForeground(clipping=False, clamp=None)):
        self.base = base

    def __call__(self, vol):
        return np.stack([self.base(vol[..., c]) for c in range(vol.shape[-1])], axis=-1).astype(np.float32)


class CTGlobalClipZScore(Normalizer):
    """Using consts: p_low, p_high, mean, std calculated on train-foreground."""
    def __init__(self, p_low, p_high, mean, std, **kwargs):
        self.p_low, self.p_high, self.mean, self.std = p_low, p_high, mean, std

    def __call__(self, vol):
        vol = np.clip(vol, self.p_low, self.p_high)
        return ((vol - self.mean) / (self.std + 1e-8)).astype(np.float32)