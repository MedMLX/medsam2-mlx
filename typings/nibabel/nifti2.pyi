"""Repository-used nibabel ``nifti2`` annotations."""

from nibabel.nifti1 import Nifti1Header, Nifti1Image

class Nifti2Header(Nifti1Header): ...


class Nifti2Image(Nifti1Image): ...
