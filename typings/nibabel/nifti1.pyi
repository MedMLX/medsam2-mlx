"""Repository-used nibabel ``nifti1`` annotations."""

import io
import os
from typing import Self

import numpy as np
from medmlx_core.typing import HostArray
from nibabel.arrayproxy import ArrayProxy
from nibabel.filebasedimages import FileBasedHeader, FileBasedImage

class Nifti1Header(FileBasedHeader):
    def as_byteswapped(self) -> Self: ...
    def set_slope_inter(self, slope: float | None, inter: float | None = None) -> None: ...


class Nifti1Image(FileBasedImage):
    dataobj: ArrayProxy | HostArray
    affine: HostArray | None
    shape: tuple[int, ...]

    @property
    def header(self) -> Nifti1Header: ...
    def __init__(
        self,
        dataobj: HostArray,
        affine: HostArray | None,
        header: Nifti1Header | None = None,
    ) -> None: ...
    def set_data_dtype(self, datatype: object) -> None: ...
    def get_data_dtype(self) -> np.dtype[np.generic]: ...
    def set_qform(
        self,
        affine: HostArray | None,
        code: int | str | None = None,
        strip_shears: bool = True,
    ) -> None: ...
    def set_sform(
        self,
        affine: HostArray | None,
        code: int | str | None = None,
    ) -> None: ...
    def to_filename(self, filename: str | os.PathLike[str], **kwargs: object) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...
