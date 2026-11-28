"""Spatial and intensity augmentation (numpy / scipy, runs in DataLoader workers).

``light`` follows the 2D reference pipeline: flips (p=0.5 per axis), 90-degree rotations (p=0.5), small
rotations (+-15 deg, p=0.2), scaling 0.7-1.4 (always), gamma 0.7-1.5 (p=0.3) and Gaussian noise (p=0.15).
``full`` uses a wider rotation range, rotations around all axes in 3D and scaling with p=0.2.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import affine_transform

FLIP_PROB = 0.5
ROT90_PROB = 0.5
ROT_PROB = 0.2
SCALE_PROB = {"light": 1.0, "full": 0.2}  # the 2D reference rescaled every training slice
SCALE_RANGE = (0.7, 1.4)
GAMMA_PROB = 0.3
GAMMA_RANGE = (0.7, 1.5)
NOISE_PROB = 0.15
NOISE_STD = (0.0, 0.05)


def _rotation_matrix(ndim: int, angles: list[float]) -> np.ndarray:
    if ndim == 2:
        a = angles[0]
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rz, ry, rx = angles
    Rz = np.array([[1, 0, 0], [0, math.cos(rz), -math.sin(rz)], [0, math.sin(rz), math.cos(rz)]])  # in-plane (y, x)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rx = np.array([[math.cos(rx), -math.sin(rx), 0], [math.sin(rx), math.cos(rx), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def spatial_transform(image: np.ndarray, label: np.ndarray, rng: np.random.Generator, mode: str) -> tuple[np.ndarray, np.ndarray]:
    ndim = label.ndim
    matrix = np.eye(ndim)
    changed = False
    if rng.random() < ROT_PROB:
        max_angle = math.radians(15 if mode == "light" else 30)
        if ndim == 2:
            angles = [rng.uniform(-max_angle, max_angle)]
        else:
            angles = [rng.uniform(-max_angle, max_angle)] + (
                [rng.uniform(-max_angle, max_angle) / 2, rng.uniform(-max_angle, max_angle) / 2] if mode == "full" else [0.0, 0.0]
            )
        matrix = matrix @ _rotation_matrix(ndim, angles)
        changed = True
    if rng.random() < SCALE_PROB.get(mode, 0.2):
        matrix = matrix / rng.uniform(*SCALE_RANGE)
        changed = True
    if changed:
        center = (np.asarray(label.shape) - 1) / 2.0
        offset = center - matrix @ center
        image = np.stack([affine_transform(c, matrix, offset, order=1, mode="reflect") for c in image]).astype(np.float32)
        label = affine_transform(label, matrix, offset, order=0, mode="constant", cval=0).astype(np.uint8)
    for axis in range(ndim):
        if rng.random() < FLIP_PROB:
            image = np.flip(image, axis=axis + 1)
            label = np.flip(label, axis=axis)
    if rng.random() < ROT90_PROB and label.shape[-1] == label.shape[-2]:
        k = int(rng.integers(0, 4))
        image = np.rot90(image, k, axes=(ndim - 1, ndim))
        label = np.rot90(label, k, axes=(ndim - 2, ndim - 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


def intensity_transform(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < GAMMA_PROB:
        gamma = rng.uniform(*GAMMA_RANGE)
        mn, mx = image.min(), image.max()
        rngv = max(mx - mn, 1e-8)
        image = ((image - mn) / rngv) ** gamma * rngv + mn
    if rng.random() < NOISE_PROB:
        image = image + rng.normal(0.0, rng.uniform(*NOISE_STD), size=image.shape)
    return image.astype(np.float32)


def augment(image: np.ndarray, label: np.ndarray, rng: np.random.Generator, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == "none":
        return image, label
    image, label = spatial_transform(image, label, rng, mode)
    return intensity_transform(image, rng), label
