"""Compute latency targets from complete SD boots, keeping I/O disjoint."""

from statistics import median


def required_factor(totals, parts, target_us):
    """Smallest common speedup, rounded up to 0.001x, or None if unreachable."""
    fixed = [t - p for t, p in zip(totals, parts, strict=True)]

    def fits(rate):
        # Compare the two central values without rounding fractional us.
        times = sorted(f * rate + p * 1000 for f, p in zip(fixed, parts, strict=True))
        i = len(times) // 2
        return times[i] + times[-1 - i] <= 2 * target_us * rate

    # The fixed times and budget are integers. If a finite speedup can
    # meet the budget, shrinking every part below 0.5 us suffices even
    # for the mean of the two middle boots, including ties.
    low, high = 999, 2000 * max(parts) + 1000
    if not fits(high):
        return None
    while high - low > 1:
        mid = (high + low) // 2
        if fits(mid):
            high = mid
        else:
            low = mid
    return high / 1000


def scenarios(samples, target_us):
    """Rank by median outside time. Recompute the median after each change."""
    totals = [s["elapsed_us"] for s in samples]
    stages = [s.get("stages", {}) for s in samples]
    names = sorted(set().union(*stages))
    components = []
    for name in names:
        values = [
            p["elapsed_us"] - p["read_us"] - p["write_us"]
            if (p := row.get(name))
            else 0
            for row in stages
        ]
        components.append((name, values))
    if all(s.get("files") for s in samples):
        io = [sum(f["read_us"] + f["write_us"] for f in s["files"]) for s in samples]
        components.append(("all file I/O", io))

    parts = [0] * len(samples)
    for name, values in sorted(components, key=lambda x: -median(x[1])):
        if not any(values):
            continue
        parts = [p + v for p, v in zip(parts, values, strict=True)]
        fixed = [t - p for t, p in zip(totals, parts, strict=True)]
        if min(fixed) < 0:
            raise ValueError("components exceed recorded time")
        twice = median(f + p / 2 for f, p in zip(fixed, parts, strict=True))
        yield name, twice, median(fixed), required_factor(totals, parts, target_us)


def display(report, cores, target_us):
    samples = [s for s in report["samples"] if s["cores"] == cores]
    actual = median(s["elapsed_us"] for s in samples)
    if actual == int(actual):
        actual = int(actual)
    print(f"Median budget {target_us:,} us, measured {actual:,} us")
    if actual <= target_us:
        return None
    gap = actual - target_us
    print(
        f"Need to save {gap:,} us ({gap / actual:.2%}), {actual / target_us:.3f}x overall"
    )
    if any(s.get("stages") or s.get("files") for s in samples):
        print(
            "Estimates, cumulative phases outside file I/O. File I/O is a separate row."
        )
        print("Add to scope                At 2x (ms)   If free (ms)   Required")
        for name, twice, floor, rate in scenarios(samples, target_us):
            factor = "unreachable" if rate is None else f"{rate:.3f}x"
            print(
                f"+ {name:<22} {twice / 1000:13,.3f} {floor / 1000:14,.3f}   {factor}"
            )
    unit = "core" if cores == 1 else "cores"
    return f"{cores} {unit} exceeded the {target_us} us median budget by {gap} us"
