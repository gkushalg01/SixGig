"""Paired comparison of two LIBERO evaluations that ran the same tasks and seeds.

Each episode is matched by (suite, task_id, episode index). The exact two-sided
McNemar test uses only the discordant episodes: those one variant solved and the
other did not.

Each argument is either a harness record (results/<suite>/smolvla_libero_eval_*.json,
which stores per-episode outcomes since 2026-11-27) or a lerobot eval_info.json
(results/tmp/lerobot-eval/<variant>-<time>/eval_info.json).

    python scripts/compare_paired.py BASE.json VARIANT.json [VARIANT.json ...]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def outcomes(path: Path) -> dict[tuple[str, int, int], bool]:
    data = json.loads(path.read_text())
    if "metrics" in data:
        tasks = [(t["suite"], t["task_id"], t.get("episode_successes")) for t in data["metrics"]["per_task"]]
    else:
        tasks = [(t["task_group"], t["task_id"], t["metrics"]["successes"]) for t in data["per_task"]]
    if any(s is None for _, _, s in tasks):
        raise SystemExit(f"{path} has no per-episode outcomes; pass its lerobot eval_info.json instead")
    return {(suite, task, i): bool(s) for suite, task, eps in tasks for i, s in enumerate(eps)}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    args = parser.parse_args(argv)

    base = outcomes(args.base)
    print(f"base: {args.base}  {sum(base.values())}/{len(base)}")
    for path in args.variants:
        var = outcomes(path)
        if var.keys() != base.keys():
            raise SystemExit(f"{path} does not cover the same episodes as the base")
        b = sum(base[k] and not var[k] for k in base)
        c = sum(var[k] and not base[k] for k in base)
        print(
            f"{path}: {sum(var.values())}/{len(var)}  base-only={b} variant-only={c} "
            f"agree={len(base) - b - c}  McNemar exact p={mcnemar_exact(b, c):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
