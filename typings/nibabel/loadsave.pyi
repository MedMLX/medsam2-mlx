"""Repository-used nibabel ``loadsave`` annotations."""

from pathlib import Path

from nibabel.filebasedimages import FileBasedImage

def load(filename: str | Path) -> FileBasedImage: ...
def save(img: FileBasedImage, filename: str | Path) -> None: ...
