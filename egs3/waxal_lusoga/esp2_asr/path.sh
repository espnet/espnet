#!/bin/bash
# Environment for this recipe: the ESPnet checkout, the shared ESP2ASR
# template and this recipe on PYTHONPATH, and ESPnet's Python environment.

export PYTHONPATH=../../../:../../TEMPLATE/esp2_asr:${PWD}:${PYTHONPATH:-}

source ../../../tools/activate_python.sh
source ../../../tools/extra_path.sh
