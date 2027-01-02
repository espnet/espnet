"""Errors shared by the ESPnet3 launcher and its config helpers."""


class ConfigError(ValueError):
    """Raised when an ESPnet3 runtime config cannot be resolved safely."""
