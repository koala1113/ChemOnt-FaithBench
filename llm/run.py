"""Run episodes for a set of conditions x molecules x repeats, resuming from the cache.

Usage (from the repository root):
    python -m llm.run --out runs/pilot.jsonl --sample pilot --conditions G1 G2 G3 G4 G5 G6
    python -m llm.run --out runs/main.jsonl --sample all
    python -m llm.run --out runs/main.jsonl --sample noise --conditions G1 G4 G3 --repeats 3
    python -m llm.run --out runs/random_smiles.jsonl --sample all --conditions G1 G3 \
        --variant random

--sample pilot  20 molecules: 7/7/6 per tier, distinct classes, spread over complexity tiers
--sample all    the whole benchmark
--sample noise  150 molecules for the noise floor (paper §5.5), stratified by tier x complexity
                tier in proportion to the benchmark. Repeat 0 is the main run's episode (same
                cache key), so --repeats 3 adds only repeats 1 and 2

--variant canonical  the benchmark's canonical SMILES (default)
--variant random     the frozen random SMILES of the same molecule (paper §5.5,
                     benchmark/benchmark_v1_random_smiles.csv, made by pipeline.random_smiles);
                     the variant is part of the cache key

Episodes still to run are shuffled (--seed) so that conditions and molecules are spread over
the run's time span rather than run in blocks. Finished episodes already in --out are skipped;
API errors are printed and not cached, so a re-run with the same arguments retries them. Exits
with status 1 if any episode failed.
"""

import argparse
import asyncio
import dataclasses
import random
import sys
import time
from pathlib import Path
from typing import cast

import pandas as pd

import paths
from llm import prompts
from llm.agent import Episode
from llm.client import EpisodeCache, make_client
from llm.config import CONFIG

NOISE_SIZE = 150
WARM_WAIT_S = 5  # seconds for the API to build the prefix cache after the warm-up episodes


def pilot_sample(bench: pd.DataFrame, seed: int) -> pd.DataFrame:
    """20 molecules, tiers 7/7/6, all of different classes, complexity tiers rotated."""
    tiers = ["Known-human", "Named-NP", "Unnamed-NP"]
    per_tier = dict(zip(tiers, (7, 7, 6), strict=True))
    classes = bench["class"].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()
    cx = ["Low", "Medium", "High"]
    picked: list[pd.Series] = []
    k = 0
    for tier in tiers:
        for _ in range(per_tier[tier]):
            cls = classes[k]
            pool = bench[(bench["class"] == cls) & (bench["tier"] == tier)]
            want = pool[pool["complexity_tier"] == cx[k % 3]]
            picked.append((want if len(want) else pool).sample(1, random_state=seed).iloc[0])
            k += 1
    return pd.DataFrame(picked).reset_index(drop=True)


def noise_sample(bench: pd.DataFrame, seed: int, n: int = NOISE_SIZE) -> pd.DataFrame:
    """n molecules stratified by tier x complexity tier, in proportion to the benchmark
    (largest-remainder rounding), drawn at random within each cell."""
    cells = bench.groupby(["tier", "complexity_tier"]).size()
    quota = cells / cells.sum() * n
    take = quota.astype(int)
    for cell in (quota - take).sort_values(ascending=False).index[: n - take.sum()]:
        take[cell] += 1
    parts = []
    for cell, k in take.items():
        t, c = cast(tuple[str, str], cell)
        cell_mols = bench[(bench["tier"] == t) & (bench["complexity_tier"] == c)]
        parts.append(cell_mols.sample(int(k), random_state=seed))
    return pd.concat(parts).sort_values("mol_id").reset_index(drop=True)


SAMPLES = {"pilot": pilot_sample, "noise": noise_sample}


async def main_async(a: argparse.Namespace) -> int:
    """Run the episodes; returns the number that failed."""
    # the config stored with every record carries the concurrency actually used
    cfg = dataclasses.replace(CONFIG, concurrency=a.concurrency or CONFIG.concurrency)
    bench = pd.read_csv(paths.BENCHMARK)
    mols = SAMPLES[a.sample](bench, a.seed) if a.sample in SAMPLES else bench
    if a.variant == "random":
        rnd = pd.read_csv(paths.RANDOM_SMILES).set_index("mol_id")["smiles_random"]
        mols = mols.assign(smiles=mols["mol_id"].map(rnd))
        if mols["smiles"].isna().any():
            raise SystemExit(f"molecules missing from {paths.RANDOM_SMILES}")
    if a.limit:
        mols = mols.head(a.limit)
    cache = EpisodeCache(a.out)
    client = make_client(cfg)
    sem = asyncio.Semaphore(cfg.concurrency)
    episodes = [
        Episode(
            client,
            cfg,
            prompts.CONDITIONS[c],
            str(r.mol_id),
            str(r.smiles),
            str(r.iupac),
            rep,
            a.effort,
            a.variant,
        )
        for rep in range(a.repeats)
        for c in a.conditions
        for r in mols.itertuples()
    ]
    todo = [e for e in episodes if e.key not in cache]
    random.Random(a.seed).shuffle(todo)
    print(f"{len(episodes)} episodes, {len(episodes) - len(todo)} cached, {len(todo)} to run")
    if a.dry_run:
        await client.close()
        return 0
    done = failed = 0
    t0 = time.perf_counter()

    async def one(e: Episode) -> None:
        nonlocal done, failed
        async with sem:
            try:
                await cache.add(await e.run())
                done += 1
            except Exception as exc:  # API errors after the SDK's retries: report, don't cache
                failed += 1
                print(f"  ERROR {e.cond.name} {e.mol_id}: {type(exc).__name__}: {exc}")
            n = done + failed
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  ({time.perf_counter() - t0:.0f}s, {failed} errors)")

    # Warm the prefix cache before going concurrent: one tool-free and one tool-using episode
    # (their request prefixes differ by the tool definitions), run one after the other.
    warm = [
        e
        for e in (
            next((e for e in todo if e.cond.paradigm != "agent"), None),
            next((e for e in todo if e.cond.paradigm == "agent"), None),
        )
        if e is not None
    ]
    for e in warm:
        await one(e)
    if warm and len(todo) > len(warm):
        await asyncio.sleep(WARM_WAIT_S)
    await asyncio.gather(*(one(e) for e in todo if e not in warm))
    await client.close()
    print(f"finished: {done} cached, {failed} errors -> {a.out}")
    if failed:
        print("re-run the same command to retry the failed episodes", file=sys.stderr)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", choices=["pilot", "noise", "all"], default="pilot")
    ap.add_argument("--conditions", nargs="+", default=list(prompts.CONDITIONS))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--effort", default=None, help="override reasoning_effort (none/low/high/max)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N molecules")
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="molecule samples and run order")
    ap.add_argument("--variant", choices=["canonical", "random"], default="canonical")
    ap.add_argument("--dry-run", action="store_true", help="count episodes, call nothing")
    if asyncio.run(main_async(ap.parse_args())):
        sys.exit(1)


if __name__ == "__main__":
    main()
