"""Enhancement system for ESPnet3."""

import logging

from espnet3.systems.base.system import BaseSystem

logger = logging.getLogger(__name__)


class ESP2EnhSystem(BaseSystem):
    """Speech enhancement system.

    Examples:
        >>> [s.name for s in ESP2EnhSystem.stages[:3]]
        ['create_dataset', 'collect_stats', 'train']
    """
