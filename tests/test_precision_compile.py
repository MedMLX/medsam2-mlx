"""Precision tier contracts, FP32 invariants, and cycle-free compilation for MedSAM2."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import medmlx_core.weights as core_weights
import mlx.core as mlx_core
import nibabel as nib
import numpy as np
import pytest
from medmlx_core import cli as core_cli
from medmlx_core.errors import InvalidInputError
from medmlx_core.precision_tiers import PRECISIONS, Precision
from mlx.utils import tree_flatten
from nibabel.nifti1 import Nifti1Image
from nibabel.nifti2 import Nifti2Image

from medsam2_mlx import medmlx, transformer
from medsam2_mlx._runtime import import_mlx
from medsam2_mlx._types import FloatArray, HostArray, ImageFeatures, PointInputs, RunnerArguments
from medsam2_mlx.config import SAM2_1_HIERA_T512, Sam2Config
from medsam2_mlx.mlx_model import create_model
from medsam2_mlx.mlx_predictor import build_predictor
from medsam2_mlx.mlx_weights import load_network
from medsam2_mlx.precision import sdpa_fp32_softmax
from medsam2_mlx.request import MedSAM2RuntimeConfig
from tests.conftest import small_config

if TYPE_CHECKING:
    from mlx.core import array


def _seeded_state(config: Sam2Config, seed: int = 17) -> dict[str, FloatArray]:
    """Build deterministic finite FP32 weights matching ``config``'s parameter tree."""
    model = create_model(apply_postprocessing=False, config=config)
    rng = np.random.default_rng(seed)
    weights: dict[str, FloatArray] = {}
    for name, value in tree_flatten(model.parameters()):
        shape = tuple(int(dim) for dim in value.shape)
        if name.endswith(".weight") and len(shape) == 1 and "norm" in name:
            arr = np.ones(shape, dtype=np.float32)
        elif name.endswith(".bias"):
            arr = np.zeros(shape, dtype=np.float32)
        else:
            scale = 0.05 if len(shape) >= 2 else 0.02
            arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        weights[name] = arr
    return weights


def _scalar_float(value: array) -> float:
    mx = import_mlx()
    mx.eval(value)
    return float(np.asarray(value.astype(mx.float32), dtype=np.float32).item())


def _max_abs_diff(actual: array, expected: array) -> float:
    mx = import_mlx()
    return _scalar_float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))))


def _rel_l2(actual: array, expected: array) -> float:
    mx = import_mlx()
    a = actual.astype(mx.float32)
    b = expected.astype(mx.float32)
    num = mx.sqrt(mx.sum((a - b) ** 2))
    den = mx.maximum(mx.sqrt(mx.sum(b**2)), 1e-12)
    return _scalar_float(num / den)


def _eval_features(*items: ImageFeatures) -> None:
    mx = import_mlx()
    arrays: list[array] = []
    for item in items:
        arrays.extend(item["backbone_fpn"])
        arrays.extend(item["vision_pos_enc"])
    mx.eval(*arrays)


def _read_mask_nifti(path: str) -> HostArray:
    image = nib.load(path)
    assert isinstance(image, (Nifti1Image, Nifti2Image))
    return np.asanyarray(image.dataobj)


def test_source_fp32_compiled_matches_eager_and_invalidates_on_weight_update() -> None:
    """Compiled source-fp32 matches eager exactly across shapes, pointers, and weight reloads."""
    mx = import_mlx()
    config = small_config()
    state_a = _seeded_state(config, seed=101)
    state_b = _seeded_state(config, seed=202)
    model = load_network(
        state_a, apply_postprocessing=False, config=config, precision="source-fp32"
    )

    rng = np.random.default_rng(7)
    size = config.image_size
    feat_side = size // config.backbone_stride
    seq_len = feat_side * feat_side
    img1 = mx.array(rng.standard_normal((1, 3, size, size)).astype(np.float32))
    img2 = mx.array(rng.standard_normal((2, 3, size, size)).astype(np.float32))
    curr = mx.array(rng.standard_normal((seq_len, 1, config.hidden_dim)).astype(np.float32))
    curr_pos = mx.array(rng.standard_normal((seq_len, 1, config.hidden_dim)).astype(np.float32))
    mem_ptr8 = mx.array(
        rng.standard_normal((seq_len * 2 + 8, 1, config.mem_dim)).astype(np.float32)
    )
    mem_ptr8_pos = mx.array(
        rng.standard_normal((seq_len * 2 + 8, 1, config.mem_dim)).astype(np.float32)
    )
    # Same total memory length as mem_ptr8, but with 1 spatial grid + (seq_len + 8) pointer tokens,
    # proving num_obj_ptr_tokens is never frozen to the first traced value for a given tensor shape.
    alt_ptrs = seq_len + 8
    mem_no_ptr = mx.array(rng.standard_normal((seq_len, 1, config.mem_dim)).astype(np.float32))
    mem_no_ptr_pos = mx.array(rng.standard_normal((seq_len, 1, config.mem_dim)).astype(np.float32))
    mx.eval(img1, img2, curr, curr_pos, mem_ptr8, mem_ptr8_pos, mem_no_ptr, mem_no_ptr_pos)

    try:
        mlx_core.disable_compile()
        eager_img1 = model.image_encoder(img1)
        eager_img2 = model.image_encoder(img2)
        eager_ma0 = model.memory_attention(
            curr, mem_no_ptr, curr_pos, mem_no_ptr_pos, num_obj_ptr_tokens=0
        )
        eager_ma8 = model.memory_attention(
            curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=8
        )
        eager_ma_alt = model.memory_attention(
            curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=alt_ptrs
        )
        _eval_features(eager_img1, eager_img2)
        mx.eval(eager_ma0, eager_ma8, eager_ma_alt)
    finally:
        mlx_core.enable_compile()

    comp_img1 = model.image_encoder(img1)
    comp_img2 = model.image_encoder(img2)
    comp_ma0 = model.memory_attention(
        curr, mem_no_ptr, curr_pos, mem_no_ptr_pos, num_obj_ptr_tokens=0
    )
    comp_ma8 = model.memory_attention(
        curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=8
    )
    comp_ma_alt = model.memory_attention(
        curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=alt_ptrs
    )
    _eval_features(comp_img1, comp_img2)
    mx.eval(comp_ma0, comp_ma8, comp_ma_alt)

    for comp, eager in ((comp_img1, eager_img1), (comp_img2, eager_img2)):
        for level_c, level_e in zip(comp["backbone_fpn"], eager["backbone_fpn"], strict=True):
            assert _max_abs_diff(level_c, level_e) == 0.0
        for pos_c, pos_e in zip(comp["vision_pos_enc"], eager["vision_pos_enc"], strict=True):
            assert _max_abs_diff(pos_c, pos_e) == 0.0
    for comp_m, eager_m in (
        (comp_ma0, eager_ma0),
        (comp_ma8, eager_ma8),
        (comp_ma_alt, eager_ma_alt),
    ):
        assert _max_abs_diff(comp_m, eager_m) == 0.0
    assert _max_abs_diff(comp_ma8, comp_ma_alt) > 1e-4

    # Compiled caches must stay outside Module.state so mx.eval(model.state) remains valid.
    mx.eval(model.parameters())
    assert "_compiled" not in model.image_encoder.state
    assert "_compiled_by_ptrs" not in model.memory_attention.state

    # Reloading weights must invalidate compiled graphs for both encoder and memory attention.
    model.load_weights([(k, mx.array(v)) for k, v in state_b.items()], strict=True)
    mx.eval(model.parameters())
    try:
        mlx_core.disable_compile()
        eager_img_b = model.image_encoder(img1)
        eager_ma_b = model.memory_attention(
            curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=8
        )
        _eval_features(eager_img_b)
        mx.eval(eager_ma_b)
    finally:
        mlx_core.enable_compile()

    comp_img_b = model.image_encoder(img1)
    comp_ma_b = model.memory_attention(
        curr, mem_ptr8, curr_pos, mem_ptr8_pos, num_obj_ptr_tokens=8
    )
    _eval_features(comp_img_b)
    mx.eval(comp_ma_b)
    assert _max_abs_diff(comp_img_b["vision_features"], eager_img_b["vision_features"]) == 0.0
    assert _max_abs_diff(comp_ma_b, eager_ma_b) == 0.0
    assert _max_abs_diff(comp_img_b["vision_features"], comp_img1["vision_features"]) > 1e-4
    assert _max_abs_diff(comp_ma_b, comp_ma8) > 1e-4


@pytest.mark.parametrize("precision", ["source-fp32", "fast-bf16"])
def test_compiled_encoder_and_memory_attention_are_cycle_free(precision: Precision) -> None:
    """Deleting a compiled model immediately releases weights and active memory without GC."""
    mx = import_mlx()

    # Warm global static 512px positional tables once before taking the active-memory baseline.
    warm = create_model(apply_postprocessing=False, config=SAM2_1_HIERA_T512, precision=precision)
    sample = mx.zeros((1, 3, 512, 512), dtype=mx.float32)
    curr = mx.zeros((1024, 1, 256), dtype=mx.float32)
    mem = mx.zeros((1028, 1, 64), dtype=mx.float32)
    warm_out = warm.image_encoder(sample)
    warm_ma = warm.memory_attention(curr, mem, curr, mem, num_obj_ptr_tokens=4)
    _eval_features(warm_out)
    mx.eval(warm_ma)
    del warm, warm_out, warm_ma, sample, curr, mem
    gc.collect()
    mx.clear_cache()

    baseline_active = mx.get_active_memory()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        model = create_model(
            apply_postprocessing=False, config=SAM2_1_HIERA_T512, precision=precision
        )
        mx.eval(model.parameters())
        full_img = mx.zeros((1, 3, 512, 512), dtype=mx.float32)
        full_curr = mx.zeros((1024, 1, 256), dtype=mx.float32)
        full_mem = mx.zeros((1028, 1, 64), dtype=mx.float32)
        enc_out = model.image_encoder(full_img)
        ma_out = model.memory_attention(
            full_curr, full_mem, full_curr, full_mem, num_obj_ptr_tokens=4
        )
        _eval_features(enc_out)
        mx.eval(ma_out)

        model_ref = weakref.ref(model)
        enc_ref = weakref.ref(model.image_encoder)
        ma_ref = weakref.ref(model.memory_attention)
        peak_active = mx.get_active_memory()
        assert peak_active - baseline_active > 50_000_000

        del model, enc_out, ma_out, full_img, full_curr, full_mem
        assert model_ref() is None
        assert enc_ref() is None
        assert ma_ref() is None
        # Allow a tiny <= 4 KiB tolerance for MLX's internal global RNG state; all ~100-156 MB of
        # weights and activations must be freed immediately without cyclic GC.
        assert mx.get_active_memory() - baseline_active <= 4096
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()
        mx.clear_cache()


def test_fast_bf16_weight_layout_and_fp32_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """fast-bf16 casts encoder trunk & memory-attention linears; norms/RoPE/softmax stay FP32."""
    mx = import_mlx()
    config = small_config()
    state = _seeded_state(config, seed=33)
    model_fp32 = load_network(
        state, apply_postprocessing=True, config=config, precision="source-fp32"
    )
    model_bf16 = load_network(
        state, apply_postprocessing=True, config=config, precision="fast-bf16"
    )

    fp32_params = dict(tree_flatten(model_fp32.parameters()))
    bf16_params = dict(tree_flatten(model_bf16.parameters()))
    assert set(bf16_params) == set(fp32_params)
    for name, tensor in bf16_params.items():
        assert tuple(tensor.shape) == tuple(fp32_params[name].shape)
        in_trunk = name.startswith("image_encoder.trunk.")
        in_mem_attn = name.startswith("memory_attention.")
        is_norm = ".norm" in name
        is_pos = "pos_embed" in name
        if (in_trunk or in_mem_attn) and not is_norm and not is_pos:
            assert tensor.dtype == mx.bfloat16, name
        else:
            assert tensor.dtype == mx.float32, name

    # Verify RoPE receives strictly FP32 tensors under fast-bf16.
    seen_rope_dtypes: list[tuple[object, object, object]] = []
    real_apply_rope = transformer.apply_rope
    real_apply_rope_keys = transformer.apply_rope_keys

    def spy_rope(x: array, cos: array, sin: array) -> array:
        seen_rope_dtypes.append((x.dtype, cos.dtype, sin.dtype))
        return real_apply_rope(x, cos, sin)

    def spy_rope_keys(k: array, cos: array, sin: array, rows: int) -> array:
        seen_rope_dtypes.append((k.dtype, cos.dtype, sin.dtype))
        return real_apply_rope_keys(k, cos, sin, rows)

    monkeypatch.setattr(transformer, "apply_rope", spy_rope)
    monkeypatch.setattr(transformer, "apply_rope_keys", spy_rope_keys)

    feat_side = config.image_size // config.backbone_stride
    seq_len = feat_side * feat_side
    curr = mx.ones((seq_len, 1, config.hidden_dim), dtype=mx.float32)
    mem = mx.ones((seq_len + 4, 1, config.mem_dim), dtype=mx.float32)
    out = model_bf16.memory_attention(curr, mem, curr, mem, num_obj_ptr_tokens=4)
    mx.eval(out)
    assert out.dtype == mx.float32
    assert seen_rope_dtypes
    assert all(all(dt == mx.float32 for dt in triple) for triple in seen_rope_dtypes)

    # Verify sdpa_fp32_softmax keeps softmax normalization in FP32 on non-FlashAttention dims
    # (16, 256): with v=1 across 4096 keys, exact output is 1.0; BF16 denominator accumulation
    # drifts markedly further from 1.0 than FP32 softmax (precise=True).
    rng = np.random.default_rng(55)
    for head_dim in (16, 256):
        q = mx.array(rng.standard_normal((1, 1, 16, head_dim)).astype(np.float32) * 0.5)
        k = mx.array(rng.standard_normal((1, 1, 4096, head_dim)).astype(np.float32) * 0.5)
        v = mx.ones((1, 1, 4096, head_dim), dtype=mx.bfloat16)
        qb, kb = q.astype(mx.bfloat16), k.astype(mx.bfloat16)
        scale = head_dim**-0.5
        actual = sdpa_fp32_softmax(qb, kb, v, scale=scale)
        naive = (
            mx.softmax(
                (qb @ mx.swapaxes(kb, -1, -2)) * mx.array(scale, dtype=mx.bfloat16),
                axis=-1,
                precise=False,
            )
            @ v
        )
        ones = mx.ones_like(actual, dtype=mx.float32)
        err_actual = _max_abs_diff(actual, ones)
        err_naive = _max_abs_diff(naive, ones)
        assert err_actual < 0.015
        assert err_actual < err_naive * 0.5


def test_fast_bf16_matches_source_fp32_end_to_end_and_runner_propagation(tmp_path: Path) -> None:
    """fast-bf16 matches source-fp32 with FP32 logits and propagates through run/load_model."""
    mx = import_mlx()
    config = small_config()
    state = _seeded_state(config, seed=42)
    m_fp32 = load_network(state, apply_postprocessing=True, config=config, precision="source-fp32")
    m_bf16 = load_network(state, apply_postprocessing=True, config=config, precision="fast-bf16")

    rng = np.random.default_rng(19)
    size = config.image_size
    img = mx.array(rng.standard_normal((1, 3, size, size)).astype(np.float32))
    enc_fp32 = m_fp32.forward_image(img)
    enc_bf16 = m_bf16.forward_image(img)
    _eval_features(enc_fp32, enc_bf16)

    for level_bf16, level_fp32 in zip(
        enc_bf16["backbone_fpn"], enc_fp32["backbone_fpn"], strict=True
    ):
        assert level_bf16.dtype == mx.float32
        assert bool(mx.all(mx.isfinite(level_bf16)).item())
        assert _rel_l2(level_bf16, level_fp32) < 0.03

    pts: PointInputs = {
        "point_coords": mx.array([[[8.0, 8.0], [24.0, 24.0]]], dtype=mx.float32),
        "point_labels": mx.array([[2, 3]], dtype=mx.int32),
    }
    heads_fp32 = m_fp32.forward_sam_heads(
        enc_fp32["backbone_fpn"][-1],
        point_inputs=pts,
        high_res_features=enc_fp32["backbone_fpn"][:-1],
        multimask_output=False,
    )
    heads_bf16 = m_bf16.forward_sam_heads(
        enc_bf16["backbone_fpn"][-1],
        point_inputs=pts,
        high_res_features=enc_bf16["backbone_fpn"][:-1],
        multimask_output=False,
    )
    mx.eval(*heads_fp32, *heads_bf16)
    for tensor_bf16, tensor_fp32 in zip(heads_bf16, heads_fp32, strict=True):
        assert tensor_bf16.dtype == mx.float32
        assert bool(mx.all(mx.isfinite(tensor_bf16)).item())
        assert _rel_l2(tensor_bf16, tensor_fp32) < 0.05

    # Full-config runner & cohort propagation via medmlx.run and medmlx.load_model.
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    full_state = _seeded_state(SAM2_1_HIERA_T512, seed=2026)
    mx.save_safetensors(
        str(weights_dir / medmlx.CHECKPOINT_NAME),
        {k: mx.array(v) for k, v in full_state.items()},
    )
    volume_path = tmp_path / "scan.nii.gz"
    volume = rng.integers(0, 255, size=(24, 24, 2), dtype=np.int16)
    nib.save(nib.Nifti1Image(volume, np.eye(4)), volume_path)

    res_fp32 = medmlx.run(
        image_path=volume_path,
        weights_path=weights_dir,
        output_dir=tmp_path / "out_fp32",
        box_xyxy_pixels=[4, 4, 18, 18],
        propagation="forward",
        precision="source-fp32",
    )
    res_bf16 = medmlx.run(
        image_path=volume_path,
        weights_path=weights_dir,
        output_dir=tmp_path / "out_bf16",
        box_xyxy_pixels=[4, 4, 18, 18],
        propagation="forward",
        precision="fast-bf16",
    )
    assert res_fp32["details"]["precision"] == "source-fp32"
    assert res_bf16["details"]["precision"] == "fast-bf16"

    with medmlx.load_model(weights_path=weights_dir, precision="fast-bf16") as loaded:
        res_cohort = loaded.run(
            image_path=volume_path,
            output_dir=tmp_path / "out_cohort",
            box_xyxy_pixels=[4, 4, 18, 18],
            propagation="forward",
        )
    assert res_cohort["details"]["precision"] == "fast-bf16"
    mask_bf16 = _read_mask_nifti(res_bf16["outputs"]["mask"])
    mask_cohort = _read_mask_nifti(res_cohort["outputs"]["mask"])
    np.testing.assert_array_equal(mask_bf16, mask_cohort)


def test_precision_validation_cli_and_tf32_process_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate precision choices across API, CLI schema, lazy import, and TF32 subprocess."""

    def fail_download(_model_id: str) -> Path:
        pytest.fail("weights were requested before precision was validated")

    monkeypatch.setattr(core_weights, "weights_dir", fail_download)
    bad = cast(Precision, "fp16")
    with pytest.raises(InvalidInputError, match="precision"):
        create_model(precision=bad)
    with pytest.raises(InvalidInputError, match="precision"):
        load_network({}, precision=bad)
    with pytest.raises(InvalidInputError, match="precision"):
        build_predictor(MedSAM2RuntimeConfig(precision=bad))
    with pytest.raises(InvalidInputError, match="precision"):
        medmlx.load_model(precision=bad)

    volume_path = tmp_path / "slice.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((16, 16), dtype=np.int16), np.eye(4)), volume_path)
    bad_args: RunnerArguments = {
        "image_path": volume_path,
        "output_dir": tmp_path / "out",
        "box_xyxy_pixels": [2, 2, 12, 12],
        "precision": bad,
    }
    with pytest.raises(InvalidInputError, match="precision"):
        medmlx.run(**bad_args)

    # Mismatched pre-built model precision must fail fast in build_predictor.
    model_fp32 = create_model(config=small_config(), precision="source-fp32")
    with pytest.raises(InvalidInputError, match="precision"):
        build_predictor(MedSAM2RuntimeConfig(precision="fast-bf16"), model=model_fp32)

    # medmlx_core.cli exposes --precision with all three tiers and docstring help.
    parser = argparse.ArgumentParser()
    core_cli.add_options(parser, medmlx.run)
    for tier in PRECISIONS:
        parsed = parser.parse_args(
            ["--image-path", "a.nii.gz", "--output-dir", "out", "--precision", tier]
        )
        assert parsed.precision == tier
    assert "fast-bf16" in core_cli.argument_descriptions(medmlx.run.__doc__ or "").get(
        "precision", ""
    )

    # Subprocess checks: lazy MLX import across public API modules, fresh TF32 opt-in, and
    # TF32/FP32 conflict rejection.
    env_clean = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    lazy = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, medsam2_mlx\n"
            "from medsam2_mlx import build_predictor, create_model, load_model, load_network, run\n"
            "assert 'mlx' not in sys.modules\n"
            "assert medsam2_mlx.PRECISIONS == ('source-fp32', 'tf32', 'fast-bf16')\n",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env_clean,
    )
    assert lazy.returncode == 0, lazy.stderr

    # On M5+ hosts, TF32 activates cleanly in a fresh process even after importing public APIs.
    tf32_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from medmlx_core.errors import InvalidInputError\n"
            "from medmlx_core.precision_tiers import reduced_float32_matmul\n"
            "from medsam2_mlx import build_predictor, create_model, load_network\n"
            "from medsam2_mlx.precision import prepare_runtime\n"
            "try:\n"
            "    m = create_model(precision='tf32')\n"
            "except InvalidInputError:\n"
            "    print('UNSUPPORTED')\n"
            "else:\n"
            "    assert m.precision == 'tf32'\n"
            "    assert reduced_float32_matmul()\n"
            "    try:\n"
            "        prepare_runtime('source-fp32')\n"
            "    except InvalidInputError:\n"
            "        print('ACTIVE_AND_REJECTED_FP32')\n"
            "    else:\n"
            "        raise AssertionError('Expected source-fp32 rejection under TF32')\n",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env_clean,
    )
    assert tf32_probe.returncode == 0, tf32_probe.stderr
    assert tf32_probe.stdout.strip() in {"ACTIVE_AND_REJECTED_FP32", "UNSUPPORTED"}
