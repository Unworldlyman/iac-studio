import json
import os


STAGE_TO_FLAG_KEYS = {
    "train": ("batch_size", "patch_depth", "patch_height", "patch_width", "epochs"),
    "search": ("batch_size", "patch_depth", "patch_height", "patch_width", "epochs", "search_warmup_epochs", "iac_3d_bottleneck_divisor", "iac_3d_cell_width_mode"),
    "iac_train": (
        "batch_size",
        "patch_depth",
        "patch_height",
        "patch_width",
        "epochs",
        "iac_train_learning_rate",
        "iac_train_min_learning_rate",
        "iac_train_weight_decay",
        "iac_train_warmup_fraction",
        "iac_train_lr_schedule",
        "iac_train_augmentation_mode",
        "iac_train_plateau_factor",
        "iac_train_plateau_min_delta",
        "iac_train_plateau_patience",
        "iac_train_use_adamw",
        "iac_train_use_cosine_decay",
        "iac_train_early_stopping",
        "iac_train_early_stopping_patience",
        "iac_3d_bottleneck_divisor",
        "iac_3d_cell_width_mode",
    ),
    "evaluation": ("patch_depth", "patch_height", "patch_width", "eval_overlap", "eval_latency_runs", "iac_3d_bottleneck_divisor", "iac_3d_cell_width_mode"),
}


def get_default_config_dir():
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../configs/nnunet3d")
    )


def get_dataset_config_path(dataset_name, config_dir=None):
    config_dir = config_dir or get_default_config_dir()
    return os.path.join(config_dir, f"{dataset_name}.json")


def load_dataset_config(dataset_name, config_dir=None):
    config_path = get_dataset_config_path(dataset_name=dataset_name, config_dir=config_dir)
    if not os.path.exists(config_path):
        return None, config_path
    with open(config_path, "r") as f:
        return json.load(f), config_path


def _load_plan_runtime(plan_path, stage_name):
    if not plan_path or not os.path.exists(plan_path):
        return {}, None
    with open(plan_path, "r") as f:
        plan = json.load(f)
    runtime = dict(plan.get("recommended_runtime", {}).get(stage_name, {}))
    return runtime, plan_path


def resolve_stage_runtime(dataset_name, stage_name, flags_obj, plan_path=None):
    runtime = {}
    config_path = None

    if getattr(flags_obj, "use_dataset_3d_config", True):
        config, config_path = load_dataset_config(
            dataset_name=dataset_name,
            config_dir=getattr(flags_obj, "dataset_3d_config_dir", None),
        )
        if config is not None:
            stage_cfg = dict(config.get(stage_name, {}))
            patch_size = stage_cfg.pop("patch_size", None)
            if patch_size is not None:
                runtime["patch_depth"] = int(patch_size[0])
                runtime["patch_height"] = int(patch_size[1])
                runtime["patch_width"] = int(patch_size[2])

            for key, value in stage_cfg.items():
                runtime[key] = value

    else:
        config_path = None

    plan_runtime, resolved_plan_path = _load_plan_runtime(plan_path=plan_path, stage_name=stage_name)
    runtime.update(plan_runtime)

    for key in STAGE_TO_FLAG_KEYS.get(stage_name, ()):
        if key in flags_obj and flags_obj[key].present:
            runtime[key] = getattr(flags_obj, key)

    runtime.setdefault("batch_size", getattr(flags_obj, "batch_size", None))
    runtime.setdefault("patch_depth", getattr(flags_obj, "patch_depth", None))
    runtime.setdefault("patch_height", getattr(flags_obj, "patch_height", None))
    runtime.setdefault("patch_width", getattr(flags_obj, "patch_width", None))
    if "epochs" in flags_obj:
        runtime.setdefault("epochs", getattr(flags_obj, "epochs"))
    if "search_warmup_epochs" in flags_obj:
        runtime.setdefault("search_warmup_epochs", getattr(flags_obj, "search_warmup_epochs"))
    for key in (
        "iac_train_learning_rate",
        "iac_train_min_learning_rate",
        "iac_train_weight_decay",
        "iac_train_warmup_fraction",
        "iac_train_lr_schedule",
        "iac_train_augmentation_mode",
        "iac_train_plateau_factor",
        "iac_train_plateau_min_delta",
        "iac_train_plateau_patience",
        "iac_train_use_adamw",
        "iac_train_use_cosine_decay",
        "iac_train_early_stopping",
        "iac_train_early_stopping_patience",
        "iac_3d_bottleneck_divisor",
        "iac_3d_cell_width_mode",
    ):
        if key in flags_obj:
            runtime.setdefault(key, getattr(flags_obj, key))
    if "eval_overlap" in flags_obj:
        runtime.setdefault("eval_overlap", getattr(flags_obj, "eval_overlap"))
    if "eval_latency_runs" in flags_obj:
        runtime.setdefault("eval_latency_runs", getattr(flags_obj, "eval_latency_runs"))

    runtime["_plan_path"] = resolved_plan_path
    runtime["_config_path"] = config_path
    return runtime, config_path or resolved_plan_path


def _runtime_from_flags(flags_obj):
    runtime = {
        "batch_size": getattr(flags_obj, "batch_size", None),
        "patch_depth": getattr(flags_obj, "patch_depth", None),
        "patch_height": getattr(flags_obj, "patch_height", None),
        "patch_width": getattr(flags_obj, "patch_width", None),
    }
    if "epochs" in flags_obj:
        runtime["epochs"] = getattr(flags_obj, "epochs")
    if "search_warmup_epochs" in flags_obj:
        runtime["search_warmup_epochs"] = getattr(flags_obj, "search_warmup_epochs")
    if "eval_overlap" in flags_obj:
        runtime["eval_overlap"] = getattr(flags_obj, "eval_overlap")
    if "eval_latency_runs" in flags_obj:
        runtime["eval_latency_runs"] = getattr(flags_obj, "eval_latency_runs")
    return runtime
