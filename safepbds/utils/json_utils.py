import collections.abc
import os
import json


def update_dict(default_config, update_config):
    """
    Update a dictionary with another dictionary. Adapted from
    https://stackoverflow.com/questions/3232943/update-value-of-a-nested-dictionary-of-varying-depth
    """
    for k, v in update_config.items():
        if isinstance(v, collections.abc.Mapping):
            default_config[k] = update_dict(default_config.get(k, {}), v)
        else:
            default_config[k] = v
    return default_config


def load_json_config(config_path):
    config = None
    with open(config_path, "r") as f:
        config = json.load(f)
    if "default_config" in config:
        default_config_path = os.path.join(
            os.path.dirname(config_path), config["default_config"]
        )
        default_config = load_json_config(default_config_path)
        config = update_dict(default_config, config)
    return config
