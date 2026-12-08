import argparse
import copy
from pathlib import Path

import yaml


class ArgumentParser(argparse.ArgumentParser):
    """Simple implementation of ArgumentParser supporting config file

    This class is originated from https://github.com/bw2/ConfigArgParse,
    but this class is lack of some features that it has.

    - Not supporting multiple config files
    - Automatically adding "--config" as an option.
    - Not supporting any formats other than yaml
    - Not checking argument type

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_argument("--config", help="Give config file in yaml format")

    def parse_known_args(self, args=None, namespace=None):
        if args is not None:
            args = list(args)

        # Once parsing for setting from "--config"
        probe_namespace = None
        if namespace is not None:
            # Custom actions may read attributes that are not argument destinations.
            probe_namespace = copy.copy(namespace)
            for action in self._actions:
                if action.dest != argparse.SUPPRESS and hasattr(namespace, action.dest):
                    value = getattr(namespace, action.dest)
                    if isinstance(value, (list, dict, set)):
                        value = value.copy()
                    setattr(probe_namespace, action.dest, value)
        _args, _unknown = super().parse_known_args(args, probe_namespace)
        if _args.config is None:
            if namespace is None:
                return _args, _unknown
            return super().parse_known_args(args, namespace)

        if not Path(_args.config).exists():
            self.error(f"No such file: {_args.config}")

        with open(_args.config, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        if not isinstance(d, dict):
            self.error(f"Config file has non dict value: {_args.config}")

        for key in d:
            for action in self._actions:
                if key == action.dest:
                    break
            else:
                self.error(f"unrecognized arguments: {key} (from {_args.config})")

        # NOTE(kamo): Ignore "--config" from a config file
        # NOTE(kamo): Unlike "configargparse", this module doesn't check type.
        #   i.e. We can set any type value regardless of argument type.
        orig_defaults = self._defaults.copy()
        orig_action_defaults = [(action, action.default) for action in self._actions]
        try:
            self.set_defaults(**d)
            return super().parse_known_args(args, namespace)
        finally:
            self._defaults.clear()
            self._defaults.update(orig_defaults)
            for action, default in orig_action_defaults:
                action.default = default
