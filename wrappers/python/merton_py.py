"""Zero-dependency Python wrapper for the pure-Rust ``merton`` structural credit engine.

Wraps the compiled ``merton-cli`` binary (``merton``) with automatic CSV/JSON
marshaling and NumPy array return types—requiring only Python's standard library
and NumPy (plus optional duck-typed support for ``pandas.DataFrame`` inputs).

Supported models and workflows:
- Merton (1974) forward valuation & exact 2x2 Newton-Raphson asset inversion
- Bharath & Shumway (2008) / Moody's KMV rolling-window panel solver & naive DD
- Black & Cox (1976) first-passage safety-covenant barrier valuation
- Leland (1994) perpetual & Leland-Toft (1996) rollover endogenous default
- Parallel multi-firm credit-cycle stress sweeps & Vasicek (2002) Credit VaR/ES

Examples
--------
Run doctests from the repository root (after ``cargo build --release``):

>>> import numpy as np
>>> import merton_py as mp
>>> sol = mp.solve_merton(equity=62.5, equity_vol=0.48, debt=100.0,
...                       rate=0.045, payout=0.01, maturity=1.0, drift=0.08)
>>> round(sol["asset_value"], 4), round(sol["asset_vol"], 4)
(159.6585, 0.1904)
>>> sol["residual_norm"] < 1e-12
True
>>> vec = mp.solve_merton(
...     equity=np.array([62.5, 45.0, 120.0]),
...     equity_vol=np.array([0.48, 0.55, 0.30]),
...     debt=np.array([100.0, 100.0, 100.0]),
...     rate=0.045, payout=0.01, maturity=1.0, drift=0.08,
... )
>>> isinstance(vec["asset_value"], np.ndarray) and vec["asset_value"].shape == (3,)
True
>>> bool(np.all(vec["residual_norm"] < 1e-12))
True
>>> bc = mp.price_black_cox(asset=150.0, vol=0.28, debt=100.0, barrier=80.0,
...                         rate=0.045, payout=0.01, maturity=5.0, alpha=0.35)
>>> 0.0 < bc["pd_hit_q"] < bc["pd_total_q"] < 1.0
True
>>> lel = mp.price_leland(asset=100.0, vol=0.20, rate=0.06, tax=0.35,
...                       alpha=0.50, optimize=True)
>>> round(lel["optimal_leverage"], 4), round(lel["default_boundary"], 4)
(0.7496, 52.8204)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "MertonError",
    "bench",
    "demo",
    "estimate",
    "find_merton_bin",
    "parity",
    "price_black_cox",
    "price_leland",
    "price_leland_toft",
    "price_merton",
    "solve_kmv",
    "solve_merton",
    "solve_panel",
    "stress_test",
]

_EXE_SUFFIX = ".exe" if os.name == "nt" else ""
_BIN_NAMES = (f"merton{_EXE_SUFFIX}", f"merton-cli{_EXE_SUFFIX}")


class MertonError(RuntimeError):
    """Raised when the ``merton`` CLI binary cannot be located or returns an error."""


def find_merton_bin(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``merton`` (``merton-cli``) Rust executable.

    Search order:
    1. Explicit ``binary`` argument (file path or executable name on ``PATH``)
    2. ``MERTON_BIN`` / ``MERTON_CLI`` environment variables
    3. ``CARGO_TARGET_DIR/{release,debug}/merton``
    4. Repository-relative ``target/{release,debug}/merton`` and ``./target/...``
    5. ``merton`` or ``merton-cli`` on ``PATH``
    """
    if binary is not None:
        p = Path(binary)
        if p.is_file():
            return p.resolve()
        found = shutil.which(str(binary))
        if found:
            return Path(found).resolve()
        raise MertonError(f"Specified merton binary not found: {binary}")

    for env_key in ("MERTON_BIN", "MERTON_CLI"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val)
            if p.is_file():
                return p.resolve()
            found = shutil.which(val)
            if found:
                return Path(found).resolve()

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target:
        ct = Path(cargo_target)
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                candidates.append(ct / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                candidates.append(base / "target" / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    for name in _BIN_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise MertonError(
        "Could not find compiled `merton` binary. Run `cargo build --release` "
        "in the merton-rs repo, add `merton` to PATH, or set MERTON_BIN."
    )


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _fmt_float(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        return f"{float(value):.17g}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    return str(value)


def _run_cli(args: list[str], binary: str | os.PathLike[str] | None = None) -> str:
    exe = find_merton_bin(binary)
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise MertonError(f"`{exe.name} {' '.join(args[:2])}` failed: {detail}")
    return proc.stdout


def _rows_to_numpy_dict(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Convert a JSON list of row records into a column dictionary of 1D NumPy arrays."""
    if not rows:
        return {}

    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)

    out: dict[str, np.ndarray] = {}
    for k in keys:
        vals = [row.get(k, None) for row in rows]
        non_null = [v for v in vals if v is not None]
        if not non_null:
            out[k] = np.full(len(rows), np.nan, dtype=np.float64)
        elif all(isinstance(v, bool) for v in non_null) and len(non_null) == len(rows):
            out[k] = np.array(vals, dtype=bool)
        elif (
            all(isinstance(v, int) and not isinstance(v, bool) for v in non_null)
            and len(non_null) == len(rows)
        ):
            out[k] = np.array(vals, dtype=np.int64)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
            out[k] = np.array(
                [np.nan if v is None else float(v) for v in vals],
                dtype=np.float64,
            )
        else:
            out[k] = np.array(["" if v is None else str(v) for v in vals], dtype=str)
    return out


def _write_panel_csv(data: Any, dst: Path) -> None:
    """Serialize a DataFrame, dict of arrays/lists, or list of dicts to CSV."""
    # Duck-typed pandas / polars DataFrame support without importing them
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        data.to_csv(dst, index=False)
        return
    if hasattr(data, "write_csv") and hasattr(data, "columns"):
        data.write_csv(dst)
        return

    if isinstance(data, Mapping):
        if not data:
            raise ValueError("Panel column mapping cannot be empty.")
        cols = list(data.keys())
        col_arrays: list[list[Any]] = []
        n_rows: int | None = None
        for k in cols:
            v = data[k]
            if isinstance(v, (str, bytes)) or _is_scalar(v) or v is None:
                col_arrays.append([v])
            else:
                seq = np.asarray(v).ravel().tolist() if isinstance(v, np.ndarray) else list(v)
                if n_rows is None:
                    n_rows = len(seq)
                elif len(seq) != n_rows:
                    raise ValueError(
                        f"Column `{k}` has length {len(seq)}, expected {n_rows}."
                    )
                col_arrays.append(seq)
        if n_rows is None:
            n_rows = 1
        if n_rows == 0:
            raise ValueError("Panel data contains zero rows.")
        expanded = [arr * n_rows if len(arr) == 1 and n_rows > 1 else arr for arr in col_arrays]
        with dst.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for i in range(n_rows):
                writer.writerow([_fmt_float(col[i]) for col in expanded])
        return

    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        if not data:
            raise ValueError("Panel row sequence cannot be empty.")
        if isinstance(data[0], Mapping):
            cols = list(data[0].keys())
            seen = set(cols)
            for row in data[1:]:
                for k in row:
                    if k not in seen:
                        seen.add(k)
                        cols.append(k)
            with dst.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(cols)
                for row in data:
                    writer.writerow([_fmt_float(row.get(k, None)) for k in cols])
            return

    raise TypeError(
        "Unsupported panel data type. Pass a CSV path, dict of NumPy arrays/lists, "
        "list of row dicts, or a DataFrame."
    )


def _prepare_csv(data: Any, tmp_dir: Path) -> Path:
    if isinstance(data, (str, os.PathLike)):
        p = Path(data)
        if not p.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {p}")
        return p
    csv_path = tmp_dir / "panel.csv"
    _write_panel_csv(data, csv_path)
    return csv_path


def estimate(
    data: Any,
    *,
    mode: str = "auto",
    threads: int = 0,
    window: int = 12,
    ppy: float = 12.0,
    horizon: float = 1.0,
    ltd_weight: float = 0.5,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``merton estimate`` on a CSV path, dict of arrays, or DataFrame.

    Returns a dictionary containing cross-sectional summary ``estimates`` and
    NumPy-array dictionaries for ``sample_rows``, ``stress_summary``, or
    ``annual_cohorts`` (when present for the chosen ``mode``).
    """
    with tempfile.TemporaryDirectory(prefix="merton_py_") as tmp:
        tmp_dir = Path(tmp)
        csv_path = _prepare_csv(data, tmp_dir)
        out_json = tmp_dir / "estimate.json"
        _run_cli(
            [
                "estimate",
                "--input",
                str(csv_path),
                "--mode",
                str(mode),
                "--threads",
                str(int(threads)),
                "--window",
                str(int(window)),
                "--ppy",
                f"{float(ppy):.17g}",
                "--horizon",
                f"{float(horizon):.17g}",
                "--ltd-weight",
                f"{float(ltd_weight):.17g}",
                "--output",
                str(out_json),
            ],
            binary=binary,
        )
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    for array_key in ("sample_rows", "stress_summary", "annual_cohorts"):
        if array_key in payload and isinstance(payload[array_key], list):
            payload[array_key] = _rows_to_numpy_dict(payload[array_key])
    return payload


def solve_panel(
    data: Any,
    *,
    threads: int = 0,
    window: int = 12,
    ppy: float = 12.0,
    ltd_weight: float = 0.5,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Solve every firm-month row across all structural models via ``merton parity``.

    Returns
    -------
    dict
        Keys:
        - ``summary``: cross-sectional aggregate metrics
        - ``rows``: dict of 1D ``np.ndarray`` of length ``N`` for Merton (1974),
          analytical Greeks, Bharath-Shumway naive DD, Black-Cox (1976),
          Leland (1994), and Leland-Toft (1996)
        - ``kmv``: dict of 1D ``np.ndarray`` for rolling KMV windows (or ``None``)
        - ``n_rows``, ``threads``, ``elapsed_ms``
    """
    with tempfile.TemporaryDirectory(prefix="merton_py_") as tmp:
        tmp_dir = Path(tmp)
        csv_path = _prepare_csv(data, tmp_dir)
        out_json = tmp_dir / "parity.json"
        _run_cli(
            [
                "parity",
                "--input",
                str(csv_path),
                "--threads",
                str(int(threads)),
                "--window",
                str(int(window)),
                "--ppy",
                f"{float(ppy):.17g}",
                "--ltd-weight",
                f"{float(ltd_weight):.17g}",
                "--output",
                str(out_json),
            ],
            binary=binary,
        )
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    kmv_rows = payload.get("kmv_rows")
    return {
        "command": payload.get("command", "parity"),
        "n_rows": payload["n_rows"],
        "threads": payload["threads"],
        "elapsed_ms": payload["elapsed_ms"],
        "summary": payload["summary"],
        "rows": _rows_to_numpy_dict(payload.get("rows", [])),
        "kmv_window": payload.get("kmv_window"),
        "kmv": _rows_to_numpy_dict(kmv_rows) if kmv_rows else None,
    }


parity = solve_panel


def _broadcast_1d(*values: Any) -> tuple[np.ndarray, ...]:
    arrs = [np.asarray(v, dtype=np.float64) for v in values]
    bcast = np.broadcast_arrays(*arrs)
    flat = tuple(np.ascontiguousarray(a.ravel(), dtype=np.float64) for a in bcast)
    if flat[0].size == 0:
        raise ValueError("Input arrays must be non-empty.")
    return flat


def solve_merton(
    equity: float | np.ndarray | Sequence[float],
    equity_vol: float | np.ndarray | Sequence[float],
    debt: float | np.ndarray | Sequence[float],
    *,
    rate: float | np.ndarray | Sequence[float] = 0.04,
    payout: float | np.ndarray | Sequence[float] = 0.0,
    maturity: float | np.ndarray | Sequence[float] = 1.0,
    drift: float | np.ndarray | Sequence[float] | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Invert latent asset value ``V`` and volatility ``sigma_A`` via Merton (1974).

    Accepts either scalar floats (direct CLI invocation, zero temp files) or
    NumPy arrays / sequences (batched in parallel through Rust, returning 1D
    NumPy ``float64``/``int64`` arrays).
    """
    inputs = (equity, equity_vol, debt, rate, payout, maturity)
    scalar_mode = all(_is_scalar(x) for x in inputs) and (drift is None or _is_scalar(drift))
    if scalar_mode:
        args = [
            "merton",
            "--equity",
            f"{float(equity):.17g}",
            "--eq-vol",
            f"{float(equity_vol):.17g}",
            "--debt",
            f"{float(debt):.17g}",
            "--rate",
            f"{float(rate):.17g}",
            "--payout",
            f"{float(payout):.17g}",
            "--maturity",
            f"{float(maturity):.17g}",
        ]
        if drift is not None:
            args.extend(["--drift", f"{float(drift):.17g}"])
        return json.loads(_run_cli(args, binary=binary))

    if drift is None:
        e_arr, se_arr, f_arr, r_arr, d_arr, t_arr = _broadcast_1d(*inputs)
        mu_arr = None
    else:
        e_arr, se_arr, f_arr, r_arr, d_arr, t_arr, mu_arr = _broadcast_1d(*inputs, drift)

    n = e_arr.size
    panel: dict[str, Any] = {
        "firm_id": [f"F{i}" for i in range(n)],
        "period": ["2024-01"] * n,
        "equity": e_arr,
        "equity_vol": se_arr,
        "debt_face": f_arr,
        "risk_free_rate": r_arr,
        "payout_yield": d_arr,
        "maturity": t_arr,
    }
    if mu_arr is not None:
        panel["asset_drift"] = mu_arr

    res = solve_panel(panel, threads=threads, binary=binary)["rows"]
    keep = (
        "asset_value",
        "asset_vol",
        "equity_value",
        "debt_value",
        "equity_vol",
        "d1",
        "d2",
        "dd_q",
        "pd_q",
        "dd_p",
        "edf_p",
        "debt_yield",
        "credit_spread",
        "lgd_q",
        "delta",
        "gamma",
        "vega",
        "rho",
        "theta",
        "residual_norm",
        "iterations",
        "jacobian_det",
    )
    return {k: res[k] for k in keep if k in res}


def price_merton(
    asset: float | np.ndarray | Sequence[float],
    vol: float | np.ndarray | Sequence[float],
    debt: float | np.ndarray | Sequence[float],
    *,
    rate: float | np.ndarray | Sequence[float] = 0.04,
    payout: float | np.ndarray | Sequence[float] = 0.0,
    maturity: float | np.ndarray | Sequence[float] = 1.0,
    drift: float | np.ndarray | Sequence[float] | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Forward Merton (1974) equity/debt valuation, spreads, DD/EDF, and Greeks."""
    inputs = (asset, vol, debt, rate, payout, maturity)
    scalar_mode = all(_is_scalar(x) for x in inputs) and (drift is None or _is_scalar(drift))
    if scalar_mode:
        args = [
            "merton",
            "--asset",
            f"{float(asset):.17g}",
            "--vol",
            f"{float(vol):.17g}",
            "--debt",
            f"{float(debt):.17g}",
            "--rate",
            f"{float(rate):.17g}",
            "--payout",
            f"{float(payout):.17g}",
            "--maturity",
            f"{float(maturity):.17g}",
        ]
        if drift is not None:
            args.extend(["--drift", f"{float(drift):.17g}"])
        return json.loads(_run_cli(args, binary=binary))

    if drift is None:
        v_arr, sa_arr, f_arr, r_arr, d_arr, t_arr = _broadcast_1d(*inputs)
        mu_arr = None
    else:
        v_arr, sa_arr, f_arr, r_arr, d_arr, t_arr, mu_arr = _broadcast_1d(*inputs, drift)

    n = v_arr.size
    panel: dict[str, Any] = {
        "firm_id": [f"F{i}" for i in range(n)],
        "period": ["2024-01"] * n,
        "asset_value": v_arr,
        "asset_vol": sa_arr,
        "debt_face": f_arr,
        "risk_free_rate": r_arr,
        "payout_yield": d_arr,
        "maturity": t_arr,
    }
    if mu_arr is not None:
        panel["asset_drift"] = mu_arr

    res = solve_panel(panel, threads=threads, binary=binary)["rows"]
    keep = (
        "equity_value",
        "debt_value",
        "equity_vol",
        "d1",
        "d2",
        "dd_q",
        "pd_q",
        "dd_p",
        "edf_p",
        "debt_yield",
        "credit_spread",
        "lgd_q",
        "delta",
        "gamma",
        "vega",
        "rho",
        "theta",
    )
    return {k: res[k] for k in keep if k in res}


def price_black_cox(
    asset: float | np.ndarray | Sequence[float],
    vol: float | np.ndarray | Sequence[float],
    debt: float | np.ndarray | Sequence[float],
    barrier: float | np.ndarray | Sequence[float],
    *,
    gamma: float | np.ndarray | Sequence[float] = 0.0,
    maturity: float | np.ndarray | Sequence[float] = 5.0,
    rate: float | np.ndarray | Sequence[float] = 0.05,
    payout: float | np.ndarray | Sequence[float] = 0.0,
    alpha: float | np.ndarray | Sequence[float] = 0.0,
    drift: float | np.ndarray | Sequence[float] | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Black & Cox (1976) first-passage safety-covenant barrier valuation."""
    inputs = (asset, vol, debt, barrier, gamma, maturity, rate, payout, alpha)
    scalar_mode = all(_is_scalar(x) for x in inputs) and (drift is None or _is_scalar(drift))
    if scalar_mode:
        args = [
            "black-cox",
            "--asset",
            f"{float(asset):.17g}",
            "--vol",
            f"{float(vol):.17g}",
            "--debt",
            f"{float(debt):.17g}",
            "--barrier",
            f"{float(barrier):.17g}",
            "--gamma",
            f"{float(gamma):.17g}",
            "--maturity",
            f"{float(maturity):.17g}",
            "--rate",
            f"{float(rate):.17g}",
            "--payout",
            f"{float(payout):.17g}",
            "--alpha",
            f"{float(alpha):.17g}",
        ]
        if drift is not None:
            args.extend(["--drift", f"{float(drift):.17g}"])
        return json.loads(_run_cli(args, binary=binary))

    if drift is None:
        v_a, s_a, f_a, k_a, g_a, t_a, r_a, d_a, al_a = _broadcast_1d(*inputs)
        mu_a = None
    else:
        v_a, s_a, f_a, k_a, g_a, t_a, r_a, d_a, al_a, mu_a = _broadcast_1d(*inputs, drift)

    n = v_a.size
    panel: dict[str, Any] = {
        "firm_id": [f"F{i}" for i in range(n)],
        "period": ["2024-01"] * n,
        "asset_value": v_a,
        "asset_vol": s_a,
        "debt_face": f_a,
        "barrier": k_a,
        "barrier_growth": g_a,
        "maturity": t_a,
        "risk_free_rate": r_a,
        "payout_yield": d_a,
        "bankruptcy_cost": al_a,
    }
    if mu_a is not None:
        panel["asset_drift"] = mu_a

    res = solve_panel(panel, threads=threads, binary=binary)["rows"]
    return {k[3:]: v for k, v in res.items() if k.startswith("bc_")}


def price_leland(
    asset: float,
    vol: float,
    *,
    rate: float = 0.06,
    payout: float = 0.0,
    tax: float = 0.35,
    alpha: float = 0.50,
    coupon: float | None = None,
    optimize: bool = False,
    protected: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Leland (1994) perpetual endogenous default valuation or optimal capital structure."""
    args = [
        "leland",
        "--asset",
        f"{float(asset):.17g}",
        "--vol",
        f"{float(vol):.17g}",
        "--rate",
        f"{float(rate):.17g}",
        "--payout",
        f"{float(payout):.17g}",
        "--tax",
        f"{float(tax):.17g}",
        "--alpha",
        f"{float(alpha):.17g}",
    ]
    if protected:
        args.append("--protected")
    if optimize:
        args.append("--optimize")
    else:
        if coupon is None:
            raise ValueError("Provide `coupon` or set `optimize=True`.")
        args.extend(["--coupon", f"{float(coupon):.17g}"])
    return json.loads(_run_cli(args, binary=binary))


def price_leland_toft(
    asset: float,
    vol: float,
    *,
    rate: float = 0.075,
    payout: float = 0.07,
    maturity: float = 5.0,
    tax: float = 0.35,
    alpha: float = 0.50,
    coupon: float | None = None,
    principal: float | None = None,
    optimize: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Leland & Toft (1996) finite-maturity rollover debt valuation or par-issued optimum."""
    args = [
        "leland-toft",
        "--asset",
        f"{float(asset):.17g}",
        "--vol",
        f"{float(vol):.17g}",
        "--rate",
        f"{float(rate):.17g}",
        "--payout",
        f"{float(payout):.17g}",
        "--maturity",
        f"{float(maturity):.17g}",
        "--tax",
        f"{float(tax):.17g}",
        "--alpha",
        f"{float(alpha):.17g}",
    ]
    if optimize:
        args.append("--optimize")
    else:
        if coupon is None or principal is None:
            raise ValueError("Provide both `coupon` and `principal`, or set `optimize=True`.")
        args.extend(
            ["--coupon", f"{float(coupon):.17g}", "--principal", f"{float(principal):.17g}"]
        )
    return json.loads(_run_cli(args, binary=binary))


def solve_kmv(
    data: Any,
    *,
    window: int = 12,
    ppy: float = 12.0,
    horizon: float = 1.0,
    ltd_weight: float = 0.5,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run Bharath-Shumway (2008) / Moody's KMV rolling panel estimation."""
    return estimate(
        data,
        mode="kmv",
        threads=threads,
        window=window,
        ppy=ppy,
        horizon=horizon,
        ltd_weight=ltd_weight,
        binary=binary,
    )


def stress_test(
    data: Any,
    *,
    model: str = "merton",
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, np.ndarray]:
    """Run parallel credit-cycle stress sweep (Merton, Black-Cox, or Leland) + Vasicek VaR/ES."""
    with tempfile.TemporaryDirectory(prefix="merton_py_") as tmp:
        csv_path = _prepare_csv(data, Path(tmp))
        raw = _run_cli(
            [
                "stress",
                "--input",
                str(csv_path),
                "--model",
                str(model),
                "--threads",
                str(int(threads)),
            ],
            binary=binary,
        )
    return _rows_to_numpy_dict(json.loads(raw))


def bench(
    data: Any,
    *,
    mode: str = "auto",
    runs: int = 3,
    threads: int = 0,
    window: int = 12,
    ppy: float = 12.0,
    horizon: float = 1.0,
    ltd_weight: float = 0.5,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run cold + warm multi-threaded benchmark via ``merton bench``."""
    with tempfile.TemporaryDirectory(prefix="merton_py_") as tmp:
        tmp_dir = Path(tmp)
        csv_path = _prepare_csv(data, tmp_dir)
        out_json = tmp_dir / "bench.json"
        _run_cli(
            [
                "bench",
                "--input",
                str(csv_path),
                "--mode",
                str(mode),
                "--runs",
                str(int(runs)),
                "--threads",
                str(int(threads)),
                "--window",
                str(int(window)),
                "--ppy",
                f"{float(ppy):.17g}",
                "--horizon",
                f"{float(horizon):.17g}",
                "--ltd-weight",
                f"{float(ltd_weight):.17g}",
                "--output",
                str(out_json),
            ],
            binary=binary,
        )
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    for key in ("e2e_ms_runs", "warm_compute_ms_runs"):
        if key in payload and isinstance(payload[key], list):
            payload[key] = np.asarray(payload[key], dtype=np.float64)
    return payload


def demo(
    *,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the self-contained Rust showcase (``merton demo --json``)."""
    raw = _run_cli(["demo", "--threads", str(int(threads)), "--json"], binary=binary)
    payload = json.loads(raw)
    if "stress_sweep_1000_firms" in payload:
        payload["stress_sweep_1000_firms"] = _rows_to_numpy_dict(
            payload["stress_sweep_1000_firms"]
        )
    return payload


if __name__ == "__main__":
    import doctest

    failures, tests = doctest.testmod(verbose=False)
    if failures:
        raise SystemExit(f"merton_py doctests failed: {failures}/{tests}")

    print(f"merton_py: {tests}/{tests} doctests passed (binary: {find_merton_bin()})")
    sample_panel = {
        "firm_id": ["AAPL_SIM", "DISTRESSED_SIM", "IG_SIM"],
        "period": ["2025-12", "2025-12", "2025-12"],
        "equity": np.array([250.0, 18.0, 120.0]),
        "equity_vol": np.array([0.28, 0.95, 0.32]),
        "short_term_debt": np.array([40.0, 60.0, 30.0]),
        "long_term_debt": np.array([120.0, 100.0, 80.0]),
        "risk_free_rate": np.array([0.045, 0.045, 0.045]),
        "payout_yield": np.array([0.01, 0.0, 0.015]),
        "maturity": np.array([1.0, 1.0, 1.0]),
        "asset_drift": np.array([0.085, 0.06, 0.08]),
    }
    panel_out = solve_panel(sample_panel, threads=2)
    rows = panel_out["rows"]
    print(
        f"Solved {panel_out['n_rows']} firms in {panel_out['elapsed_ms']:.2f} ms | "
        f"V = {np.round(rows['asset_value'], 2)} | "
        f"DD_P = {np.round(rows['dd_p'], 3)} | "
        f"EDF_P = {np.round(rows['edf_p'] * 100.0, 3)}%"
    )
