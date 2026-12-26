"""Mini AN4 SVS dataset module: own builder, singing items."""

from egs3.mini_an4.esp2_gan_svs.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.esp2_gan_svs.dataset.dataset import MiniAn4SVSDataset as Dataset
from egs3.mini_an4.esp2_gan_svs.dataset.dataset import gather_training_text

__all__ = ["Dataset", "DatasetBuilder", "gather_training_text"]
