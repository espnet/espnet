"""Tests for `espnet3.bin.speechlm.export_checkpoint`."""

import pytest
import torch
import torch.distributed.checkpoint as dcp

from espnet3.bin.speechlm.export_checkpoint import export_checkpoint, main


def test_export_checkpoint_merges_lora_and_casts_dtype(tmp_path):
    """Merge LoRA A/B/scale into dense weights and cast floating-point tensors."""
    ckpt_dir = tmp_path / "step_10"
    base_w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    lora_a = torch.tensor([[0.5, -0.5]], dtype=torch.float32)
    lora_b = torch.tensor([[2.0], [4.0]], dtype=torch.float32)
    lora_scale = torch.tensor(0.5, dtype=torch.float32)
    int_buf = torch.tensor([1, 2, 3], dtype=torch.long)

    state = {
        "layer.q_proj.weight": base_w,
        "layer.q_proj.lora_A": lora_a,
        "layer.q_proj.lora_B": lora_b,
        "layer.q_proj.lora_scale": lora_scale,
        "emb.weight": torch.ones(2, 2, dtype=torch.float32),
        "step_idx": int_buf,
    }
    dcp.save({"model": state}, checkpoint_id=ckpt_dir, no_dist=True)

    output = tmp_path / "exported" / "model.pt"
    assert (
        main(
            [
                "--checkpoint-dir",
                str(ckpt_dir),
                "--output",
                str(output),
                "--dtype",
                "bfloat16",
            ]
        )
        == 0
    )
    saved = torch.load(output, map_location="cpu", weights_only=True)["module"]

    assert "layer.q_proj.lora_A" not in saved
    assert "layer.q_proj.lora_B" not in saved
    assert "layer.q_proj.lora_scale" not in saved
    expected = (base_w + 0.5 * (lora_b @ lora_a)).to(torch.bfloat16)
    torch.testing.assert_close(saved["layer.q_proj.weight"], expected, rtol=0, atol=0)
    assert saved["emb.weight"].dtype == torch.bfloat16
    assert saved["step_idx"].dtype == torch.long
    assert torch.equal(saved["step_idx"], int_buf)


def test_export_checkpoint_rejects_existing_output_and_incomplete_lora(tmp_path):
    ckpt_dir = tmp_path / "step_1"
    dcp.save(
        {
            "model": {
                "layer.weight": torch.zeros(2, 2),
                "layer.lora_A": torch.zeros(1, 2),
            }
        },
        checkpoint_id=ckpt_dir,
        no_dist=True,
    )
    with pytest.raises(ValueError, match="Incomplete LoRA checkpoint"):
        export_checkpoint(ckpt_dir, tmp_path / "out.pt")

    existing = tmp_path / "exists.pt"
    existing.touch()
    with pytest.raises(FileExistsError, match="already exists"):
        export_checkpoint(ckpt_dir, existing)
