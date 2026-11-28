import os


def resolve_tfrecords_3d_subdir(base_path, dataset_name, requested_subdir):
    if requested_subdir != "auto":
        return requested_subdir

    for candidate in ("tfrecords-3d", "tfrecords-3d-small"):
        if os.path.exists(os.path.join(base_path, dataset_name, candidate)):
            return candidate
    return "tfrecords-3d-small"


def get_dataset_plan_path(base_path, dataset_name, tfrecords_subdir):
    return os.path.join(base_path, dataset_name, tfrecords_subdir, "dataset_plan.json")
