"""Launch the ESC-50 classification recipe."""

from egs3.esc50.esp2_cls.src.system import ESC50System
from espnet3.systems.launch import launch

if __name__ == "__main__":
    # The system lives in this recipe, so name the shared default configs.
    launch(ESC50System, conf_package="egs3.TEMPLATE.esp2_cls")
