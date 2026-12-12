"""Fusion of top and side class counts for assembly BOMs."""

from typing import Mapping


CLASS_IDS = (0, 1, 2)


def fuse_bom_max(
    top_counts: Mapping,
    side_counts: Mapping,
) -> dict:
    """Fuse two camera counts using the maximum per LEGO class."""
    fused = {}
    for class_id in CLASS_IDS:
        top_value = top_counts.get(class_id)
        if top_value is None:
            top_value = top_counts.get(str(class_id), 0)
        side_value = side_counts.get(class_id)
        if side_value is None:
            side_value = side_counts.get(str(class_id), 0)
        fused[class_id] = max(int(top_value or 0), int(side_value or 0))
    return fused
