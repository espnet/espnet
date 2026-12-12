"""Metrics of the ESPnet2-backed speech enhancement system.

``esp2_enh`` scores its outputs with the shared
:class:`~espnet3.components.metrics.versa.VersaMetric` (SI-SNR, PESQ, STOI;
see ``egs3/TEMPLATE/esp2_enh/conf/metrics.yaml``), so it defines no metric of
its own.
"""
