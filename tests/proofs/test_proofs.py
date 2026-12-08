"""Verify Z3 SMT-LIB2 invariant proofs for memory slots, interpolation, and FP32 bit masks."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOFS, ids=lambda path: path.stem)
def test_z3_proof_unsat(proof: Path) -> None:
    """Every negated invariant in ``proof`` must return ``unsat`` within the Z3 timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver not found in PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"Expected unsat output from {proof.name}"
    assert all(line == "unsat" for line in lines), f"{proof.name}: {lines}"
