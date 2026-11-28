import os


def resolve_search_init_weights_3d(base_results_path, dataset_name, variant_name):
    init_weights_path = os.path.join(
        base_results_path,
        dataset_name,
        'nnunet3d',
        f'search-iac-{variant_name}',
        'init_weights',
        '1.000_00.weights.h5',
    )
    if os.path.exists(init_weights_path):
        return init_weights_path
    return None
