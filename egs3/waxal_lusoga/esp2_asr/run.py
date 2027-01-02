"""Entry point for the WAXAL Lusoga ESP2ASR recipe.

Run from this directory after ``. ./path.sh``. The stages are those of the
shared ASR system (espnet3/systems/esp2_asr); each reads the config given for
its role:

    python run.py --stages create_dataset train_tokenizer collect_stats \
        --training_config conf/training.yaml
    python run.py --stages train --training_config conf/training.yaml
    python run.py --stages infer measure --training_config conf/training.yaml \
        --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml

Run ``train`` in its own invocation: ``collect_stats`` removes the normalize
layer from the loaded training config, so a ``train`` stage in the same
invocation would use utterance_mvn instead of the configured global_mvn.
See README.md for the data preparation and the decoding grid.
"""

from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ASRSystem)
