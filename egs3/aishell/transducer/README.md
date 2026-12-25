# AISHELL-1 transducer recipe

Conformer encoder (12 blocks, 256 dims), pruned RNN-T and CTC losses on
characters, with speed perturbation.

## Data

The recipe reads an omniio dump of AISHELL-1 under `$OMNIIO_DUMP_ROOT`:
`audio/aishell_1/metadata.parquet`, its `blob_<n>.bin` files and
`aishell_transcript_v0.8.txt`. This recipe does not build the dump.
AISHELL-1 is distributed at <https://www.openslr.org/33/> under Apache 2.0.

## Run

```bash
. ./path.sh
python -m egs3.aishell.transducer.src.token_list  # data/char/tokens.txt
python run.py --stages train --training_config conf/training_pruned_rnnt.yaml
python run.py --stages infer measure \
    --training_config conf/training_pruned_rnnt.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
```

## Results

CER (%), 90 epochs, average of the 5 best checkpoints.

| Model | dev | test |
| --- | --- | --- |
| RNN-T | 5.21 | 5.72 |
