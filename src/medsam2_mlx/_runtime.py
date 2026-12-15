"""Apple Silicon and Metal admission for the native graph; imports remain lazy."""

from __future__ import annotations

import os
import platform
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from mlx import nn as nn
    from mlx.core import array

    mx: MlxRuntime

from medmlx_core import runtime as core_runtime
from medmlx_core.errors import InvalidInputError, MissingDependencyError
from medmlx_core.runtime import import_mlx as _import_mlx
from medmlx_core.typing import ArrayInput, MlxRuntime

_METAL_HINT = "Run medsam2-mlx on macOS arm64 with MLX installed and Metal available."
_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def _apply_cache_limit(mx: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(mx), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(mx)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    mx.set_cache_limit(target)
    _applied_cache_key = key
    return target


def import_mlx() -> MlxRuntime:
    """Return the MLX core module after admitting macOS arm64 with an available Metal GPU.

    The host admission runs once per process; it spawns ``sysctl`` subprocesses and the
    predictor calls this several times per tracked frame. Later calls only reselect
    the GPU as the default device, as the first admission does.

    Raises:
        MissingDependencyError: The host is not macOS arm64, MLX cannot be imported, or
            Metal is unavailable. There is no CPU fallback.
    """
    mx = _admit_mlx()
    mx.set_default_device(mx.gpu)
    _apply_cache_limit(mx)
    return mx


@cache
def _admit_mlx() -> MlxRuntime:
    """Admit the host and import MLX; failures raise and are not cached."""
    host = (platform.system(), platform.machine())
    if host != ("Darwin", "arm64"):
        raise MissingDependencyError(
            f"MedSAM2 requires macOS arm64 with Metal; this host is {' '.join(host)}",
            extra="mlx",
            hint=_METAL_HINT,
        )
    try:
        mx = _import_mlx()
    except MissingDependencyError as error:
        raise MissingDependencyError(str(error), extra="mlx", hint=_METAL_HINT) from error
    if not mx.metal.is_available():
        raise MissingDependencyError(
            "MedSAM2 requires Metal; no Metal device is available",
            extra="mlx",
            hint=_METAL_HINT,
        )
    return mx


def as_mx(value: ArrayInput) -> array:
    """Return ``value`` unchanged when it is already an MLX array."""
    mx = import_mlx()
    return value if isinstance(value, cast("type[array]", mx.array)) else mx.array(value)


def __getattr__(name: str) -> MlxRuntime | ModuleType:
    """Resolve ``mx`` and ``nn`` lazily so importing the package does not load MLX."""
    if name not in {"mx", "nn"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mx = import_mlx()
    value = mx if name == "mx" else import_module("mlx.nn")
    globals()[name] = value
    return value
