import torch
import torch.nn.functional as F

from espnet2.ssl.loss.hubert import HuBERTLoss


def _identity_loss(num_classes):
    loss = HuBERTLoss(num_classes, num_classes, num_classes)
    with torch.no_grad():
        for layer in (loss.decoder.final_proj, loss.decoder.label_embeddings):
            layer.weight.copy_(torch.eye(num_classes))
            layer.bias.zero_()
    return loss


def test_hubert_loss_reports_unmasked_accuracy():
    # Predictions are right on unmasked frames and wrong on masked frames.
    torch.manual_seed(0)
    num_classes = 5
    text = torch.randint(0, num_classes, (2, 20))
    mask_m = torch.zeros(2, 20, dtype=torch.bool)
    mask_m[:, 5:12] = True
    pred = torch.where(mask_m, (text + 1) % num_classes, text)
    x = F.one_hot(pred, num_classes).float()
    mask_info = {"mask_m": mask_m, "mask_u": ~mask_m}

    _, stats = _identity_loss(num_classes)([x], None, text, None, mask_info)

    assert stats["hubert_acc_m_0"] == 0.0
    assert stats["hubert_acc_u_0"] == 1.0
