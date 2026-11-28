import numpy as np


def get_augmentation_config_3d(dataset_name):
    dataset_name = (dataset_name or "").lower()

    base = {
        "flip_axes": (0, 1, 2),
        "rot90_prob": 0.3,
        "spatial_prob": 0.25,
        "rotation_deg": 12.0,
        "scale_range": (0.9, 1.1),
        "noise_prob": 0.15,
        "noise_std": 0.03,
        "blur_prob": 0.1,
        "blur_sigma": (0.5, 1.0),
        "contrast_prob": 0.15,
        "contrast_range": (0.75, 1.25),
        "brightness_prob": 0.15,
        "brightness_range": (-0.1, 0.1),
        "gamma_prob": 0.15,
        "gamma_range": (0.7, 1.5),
        "lowres_prob": 0.1,
        "lowres_scale_range": (0.5, 0.9),
        "intensity_only_on_nonzero": False,
        "spatial_axes": (1, 2),
    }

    if dataset_name == "acdc_2017":
        base.update({
            "rot90_prob": 0.5,
            "spatial_prob": 0.35,
            "rotation_deg": 15.0,
            "noise_prob": 0.2,
            "blur_prob": 0.15,
            "gamma_prob": 0.3,
            "brightness_prob": 0.2,
            "contrast_prob": 0.2,
            "intensity_only_on_nonzero": True,
            "spatial_axes": (1, 2),
        })
    elif dataset_name == "brats_2023":
        base.update({
            "rot90_prob": 0.4,
            "spatial_prob": 0.3,
            "rotation_deg": 12.0,
            "noise_prob": 0.2,
            "blur_prob": 0.15,
            "gamma_prob": 0.3,
            "brightness_prob": 0.2,
            "contrast_prob": 0.2,
            "intensity_only_on_nonzero": True,
            "spatial_axes": (1, 2),
        })
    elif dataset_name == "amos_2022":
        base.update({
            "rot90_prob": 0.2,
            "spatial_prob": 0.2,
            "rotation_deg": 10.0,
            "noise_prob": 0.1,
            "blur_prob": 0.1,
            "gamma_prob": 0.0,
            "brightness_prob": 0.1,
            "brightness_range": (-0.05, 0.05),
            "contrast_prob": 0.15,
            "contrast_range": (0.9, 1.1),
            "intensity_only_on_nonzero": False,
            "spatial_axes": (1, 2),
        })
    elif dataset_name == "kits_2023":
        base.update({
            "rot90_prob": 0.2,
            "spatial_prob": 0.2,
            "rotation_deg": 10.0,
            "noise_prob": 0.1,
            "blur_prob": 0.1,
            "gamma_prob": 0.0,
            "brightness_prob": 0.1,
            "brightness_range": (-0.05, 0.05),
            "contrast_prob": 0.15,
            "contrast_range": (0.9, 1.1),
            "intensity_only_on_nonzero": False,
            "spatial_axes": (1, 2),
        })

    return base


def get_iac_augmentation_config_3d(dataset_name, mode="light"):
    mode = (mode or "full").lower()
    if mode == "full":
        return get_augmentation_config_3d(dataset_name)
    if mode == "none":
        cfg = get_augmentation_config_3d(dataset_name)
        for key in (
            "rot90_prob",
            "spatial_prob",
            "noise_prob",
            "blur_prob",
            "contrast_prob",
            "brightness_prob",
            "gamma_prob",
            "lowres_prob",
        ):
            cfg[key] = 0.0
        return cfg
    if mode != "light":
        raise ValueError(
            f"Unsupported iac_train_augmentation_mode={mode}. "
            "Use one of: none, light, full."
        )

    cfg = get_augmentation_config_3d(dataset_name)
    dataset_name = (dataset_name or "").lower()

    cfg.update({
        "spatial_prob": min(cfg["spatial_prob"], 0.1),
        "rotation_deg": min(cfg["rotation_deg"], 7.0),
        "scale_range": (0.95, 1.05),
        "noise_prob": min(cfg["noise_prob"], 0.05),
        "blur_prob": min(cfg["blur_prob"], 0.03),
        "contrast_prob": min(cfg["contrast_prob"], 0.08),
        "brightness_prob": min(cfg["brightness_prob"], 0.08),
        "lowres_prob": 0.0,
    })

    if dataset_name in {"amos_2022", "kits_2023"}:
        cfg.update({
            "rot90_prob": min(cfg["rot90_prob"], 0.15),
            "gamma_prob": 0.0,
            "brightness_range": (-0.03, 0.03),
            "contrast_range": (0.95, 1.05),
        })
    else:
        cfg.update({
            "rot90_prob": min(cfg["rot90_prob"], 0.25),
            "gamma_prob": min(cfg["gamma_prob"], 0.1),
            "brightness_range": (-0.05, 0.05),
            "contrast_range": (0.9, 1.1),
        })

    return cfg
