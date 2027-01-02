"""ESP2S2T system package for ESPnet3.

It contains the system class, its ESPnet2 S2T task and inference runner, and
the code and metrics for serialized output training (SOT). For a recipe that
trains its own vocabulary, such as OWSM, it also contains the SentencePiece
tokenizer stage, long-form decoding, and the CER, WER and TER of ``s2t.sh``.
"""
