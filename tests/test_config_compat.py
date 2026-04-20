from config import DataConfig as RootDataConfig
from config import ExperimentConfig as RootExperimentConfig
from config import ModelConfig as RootModelConfig
from config import TrainingConfig as RootTrainingConfig
from config import build_experiment_config as build_from_root
from config import load_experiment_config as load_from_root


def test_root_and_package_config_exports_match():
    from vit_project.config import DataConfig as PackageDataConfig
    from vit_project.config import ExperimentConfig as PackageExperimentConfig
    from vit_project.config import ModelConfig as PackageModelConfig
    from vit_project.config import TrainingConfig as PackageTrainingConfig
    from vit_project.config import build_experiment_config as build_from_package
    from vit_project.config import load_experiment_config as load_from_package

    assert RootDataConfig is PackageDataConfig
    assert RootExperimentConfig is PackageExperimentConfig
    assert RootModelConfig is PackageModelConfig
    assert RootTrainingConfig is PackageTrainingConfig
    assert build_from_root is build_from_package
    assert load_from_root is load_from_package


def test_default_runtime_paths_point_to_artifacts_tree():
    from vit_project.config import load_experiment_config as load_from_package

    config = load_from_package({"model": {}, "data": {}, "training": {}})

    assert config.data.data_dir == "./artifacts/data"
    assert config.training.output_dir == "./artifacts/train/cifar100_vit"
