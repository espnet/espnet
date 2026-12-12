# ESPnet3 directory-tree stage configuration regression fixtures

These fixtures exercise the directory-tree config model used by ASRSystem.

Each stage instance is identified by its StageSpec.log_dir and stores its full
resolved snapshot directly in that directory as <stage>.yaml. There is no
<exp_dir>/config registry.

The matrix intentionally covers:
- every ASR stage independently;
- every public stage-directory CLI override;
- replay/resolution from saved stage directories;
- multi-stage sequences;
- same-data / multiple-training branching without config contamination;
- standalone inference with no training stage;
- portable YAML serialization of CLI paths.

Stage bodies are mocked. The tests exercise launch, config resolution, stage
selection, snapshot persistence and directory provenance without running model
training, inference, uploads, or external services.
