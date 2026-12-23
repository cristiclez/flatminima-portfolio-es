"""Risk lab: the real engine run on simulated markets with known truth, exported for the web.

For each volatility persistence, simulate GJR-GARCH-t returns, run the SAME rolling engine used
on market data (parameters are re-estimated, never given) and count VaR 99% exceptions for
filtered (FHS) and unfiltered historical simulation. All output is SYNTHETIC.

Usage: python -m flatminima.report.lab --out lab.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from flatminima.backtest.tests import christoffersen_cc
from flatminima.data.synthetic import simulate_garch_t
from flatminima.risk.garch import fit_garch
from flatminima.risk.rolling import rolling_risk

ALPHA, GAMMA, NU, DAILY_VOL = 0.04, 0.08, 6.0, 0.01
PERSISTENCES = (0.90, 0.95, 0.98)
WINDOW, DAYS = 1000, 400


def worst_run(hits: np.ndarray, length: int = 100) -> int:
    """Largest number of exceptions in any ``length`` consecutive days."""
    c = np.concatenate([[0], np.cumsum(np.asarray(hits, dtype=int))])
    if len(c) <= length:
        return int(c[-1])
    return int((c[length:] - c[:-length]).max())


def run_scenario(persistence: float, seed: int, days: int = DAYS, window: int = WINDOW) -> dict:
    """One simulated market through the rolling engine."""
    beta = persistence - ALPHA - GAMMA / 2
    omega = DAILY_VOL**2 * (1 - persistence)
    rng = np.random.default_rng([seed, round(persistence * 1000)])
    r, _ = simulate_garch_t(window + days, omega, ALPHA, beta, NU, rng, gamma=GAMMA)
    out = rolling_risk(pd.Series(r), window=window, refit_every=20)
    ret = out["ret"].to_numpy()
    fit = fit_garch(r[:window], compute_se=False).params
    res = {
        "persistence": persistence,
        "seed": seed,
        "estimated_persistence": float(fit.persistence),
        "failed_refits": int(out.attrs["n_failed_refits"]),
        "ret": ret,
    }
    for name, col in (("fhs", "var_99"), ("hs", "hs_var_99")):
        var = out[col].to_numpy()
        hits = ret < -var
        res[name] = {
            "var": var,
            "exceptions": int(hits.sum()),
            "worst_100": worst_run(hits),
            "cc_rejects": bool(christoffersen_cc(hits, 0.99).rejects()),
        }
    return res


def _call(a: tuple[float, int]) -> dict:
    return run_scenario(*a)


def build(n_seeds: int, n_shown: int, workers: int) -> dict:
    """Run every scenario; keep full paths for the first ``n_shown`` seeds only."""
    jobs = [(p, s) for p in PERSISTENCES for s in range(1, n_seeds + 1)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_call, jobs, chunksize=2))
    pct = lambda x: [round(100 * float(v), 2) for v in x]  # noqa: E731
    shown, summary = [], []
    for r in res:
        if r["seed"] <= n_shown:
            shown.append(
                {
                    **{k: r[k] for k in ("persistence", "seed")},
                    "estimated_persistence": round(r["estimated_persistence"], 3),
                    "ret": pct(r["ret"]),
                    **{m: {**r[m], "var": pct(-r[m]["var"])} for m in ("fhs", "hs")},
                }
            )
    for p in PERSISTENCES:
        g = [r for r in res if r["persistence"] == p]
        summary.append(
            {
                "persistence": p,
                "n": len(g),
                "failed_refits": sum(r["failed_refits"] for r in g),
                "estimated_persistence_mean": round(
                    float(np.mean([r["estimated_persistence"] for r in g])), 3
                ),
                **{
                    m: {
                        "exceptions_mean": round(
                            float(np.mean([r[m]["exceptions"] for r in g])), 2
                        ),
                        "worst_100_mean": round(float(np.mean([r[m]["worst_100"] for r in g])), 2),
                        "cc_rejections": sum(r[m]["cc_rejects"] for r in g),
                    }
                    for m in ("fhs", "hs")
                },
            }
        )
    return {
        "synthetic": True,
        "window": WINDOW,
        "days": DAYS,
        "summary": summary,
        "scenarios": shown,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("lab.json"))
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--shown", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    d = build(a.seeds, a.shown, a.workers)
    a.out.write_text(json.dumps(d), encoding="utf-8")
    for s in d["summary"]:
        print(s)


if __name__ == "__main__":
    main()
