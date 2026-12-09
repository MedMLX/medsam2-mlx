"""Session-local frame features with a byte limit and whole-batch eviction."""

from __future__ import annotations

from collections import OrderedDict

from medsam2_mlx._types import ImageFeatures


class FrameFeatureCache:
    """Keep recent feature pyramids within the requested retained-activation budget.

    Views of an encoder batch share allocations, so each batch enters and leaves as
    a unit. The top-level feature aliases the last pyramid level. Position encodings
    are broadcast views of process-wide constant tables.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.frame_bytes = 0
        self.used = 0
        self._groups: OrderedDict[int, tuple[tuple[int, ...], int]] = OrderedDict()
        self._frames: dict[int, tuple[int, ImageFeatures]] = {}

    def __contains__(self, index: int) -> bool:
        return index in self._frames

    def get(self, index: int) -> ImageFeatures | None:
        entry = self._frames.get(index)
        if entry is None:
            return None
        group, features = entry
        self._groups.move_to_end(group)
        return features

    def store(self, frames: dict[int, ImageFeatures]) -> None:
        indices = tuple(frames)
        first = indices[0]
        self.frame_bytes = sum(level.nbytes for level in frames[first]["backbone_fpn"])
        size = self.frame_bytes * len(indices)
        if size > self.limit:
            return
        while self.used + size > self.limit:
            _, (removed, removed_size) = self._groups.popitem(last=False)
            for index in removed:
                del self._frames[index]
            self.used -= removed_size
        self._groups[first] = indices, size
        self.used += size
        for index, features in frames.items():
            self._frames[index] = first, features
