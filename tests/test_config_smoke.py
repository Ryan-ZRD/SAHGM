from utils.config import load_experiment_config


def test_load_default_config():
    config = load_experiment_config("configs/sahgm_default.yaml")
    assert config.rounds == 100
    assert config.local_epochs == 5
    assert config.shared_layers == 16
