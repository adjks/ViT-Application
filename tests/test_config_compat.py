from config import ExperimentConfig as RootExperimentConfig
from config import load_experiment_config as load_from_root


def test_root_and_package_config_exports_match():
    from vit_project.config import ExperimentConfig as PackageExperimentConfig
    from vit_project.config import load_experiment_config as load_from_package

    assert RootExperimentConfig is PackageExperimentConfig
    assert load_from_root is load_from_package


def test_default_runtime_paths_point_to_artifacts_tree():
    from vit_project.config import load_experiment_config as load_from_package

    config = load_from_package({"model": {}, "data": {}, "training": {}})

    assert config.data.data_dir == "./artifacts/data"
    assert config.training.output_dir == "./artifacts/train/cifar100_vit"
