"""Rank the eight exact layouts replayed by models/depth/src/probe.rs."""

import statistics


def select(report, cores, limit=None):
    """Compare each phase across the same boots, excluding QKV and checks."""
    if (
        report["model"] != "attention"
        or report.get("options", {}).get("NOMI_MODEL_IO_PROFILE") != "ON"
    ):
        raise ValueError("expected a profiled attention replay")
    if report["chip"] == "esp32s3":
        strip, step, extra = 8, 16, 64
    elif report["chip"] == "esp32p4":
        strip, step, extra = 6, 24, 65
    else:
        raise ValueError("unknown attention replay target")

    tokens, tail = divmod(report["bytes"]["output.bin"], 64 * 4)
    if tail or not 128 <= tokens <= 37**2 + 1:
        raise ValueError("invalid compact 64-channel attention output")
    stride = (tokens + strip - 1) // strip * strip
    shapes = {
        f"{order}{tile}": (order, tile)
        for tile in range(step, 5 * step, step)
        for order in ("query", "key")
    }
    samples = [s for s in report["samples"] if s["cores"] == cores]
    if not samples:
        raise ValueError("no matching attention samples")
    for sample in samples:
        stages = sample["stages"]
        if set(stages) != shapes.keys() | {"input", "qkv", "setup", "check", "output"}:
            raise ValueError("expected the complete attention grid and its checks")
        if stages["check"]["visits"] != len(shapes):
            raise ValueError("missing attention output checks")
        if cores == 2 and not sample["parallel_jobs"]:
            raise ValueError("no parallel jobs on the two-core replay")
        for name in shapes:
            p = stages[name]
            if p["visits"] != 1 or not p["elapsed_us"] or p["read_us"] or p["write_us"]:
                raise ValueError(f"expected one timed compute phase for {name}")

    results = []
    for name, (order, tile) in shapes.items():
        times = [s["stages"][name]["elapsed_us"] for s in samples]
        # See ProjectedHead::transposed_elements and direct::EXTRA. Q, K, V
        # and the verification output are common, outside the scratch slab.
        rows = stride + (tokens + 128 if order == "query" else extra)
        results.append(
            {
                "score_order": order,
                "query_tile": tile,
                "scratch_bytes": tile * rows * 4,
                "median_us": statistics.median(times),
                "runs_us": times,
            }
        )
    results.sort(key=lambda row: (row["median_us"], row["scratch_bytes"]))
    best = next(
        (row for row in results if limit is None or row["scratch_bytes"] <= limit),
        None,
    )
    if best is None:
        smallest = min(row["scratch_bytes"] for row in results)
        raise ValueError(f"no plan fits {limit} B, minimum is {smallest} B")
    return {
        "chip": report["chip"],
        "cores": cores,
        "tokens": tokens,
        "depth": 64,
        "q_stride": stride,
        "k_stride": stride,
        "max_scratch_bytes": limit,
        "selected": best,
        "candidates": results,
    }


def display(plan):
    print(
        f"First encoder head, {plan['tokens']} tokens, "
        f"{plan['cores']} cores, medians from matching boots"
    )
    print("Order   Q tile   Scratch (B)    Time (ms)")
    for row in plan["candidates"]:
        label = ""
        if (
            plan["max_scratch_bytes"] is not None
            and row["scratch_bytes"] > plan["max_scratch_bytes"]
        ):
            label = "  over budget"
        elif row == plan["selected"]:
            label = "  selected"
        print(
            f"{row['score_order']:<6} {row['query_tile']:>7}"
            f" {row['scratch_bytes']:>13,} {row['median_us'] / 1000:>12,.3f}{label}"
        )
