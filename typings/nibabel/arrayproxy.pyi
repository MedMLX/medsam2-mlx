"""Repository-used nibabel ``ArrayProxy`` annotations."""

from medmlx_core.typing import HostArray

class ArrayProxy:
    slope: float
    inter: float
    offset: int
    shape: tuple[int, ...]

    def get_unscaled(self) -> HostArray: ...
    def __array__(self, dtype: object = None) -> HostArray: ...
