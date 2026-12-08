"""Statistics for comparing systems on the same benchmark items (no torch import).

- `wilson`: Wilson score interval of a proportion.
- `mcnemar`: exact two-sided McNemar test on the discordant pairs of two systems.
- `paired_bootstrap`: seeded paired bootstrap of a mean difference (accuracy difference for 0/1 scores).
- `compare`: all of the above for two result lists matched by item id.
- `auroc`: area under the ROC curve (rank statistic, ties get average ranks).
- `summary_row` / `comparison_rows` / `table`: rows and a Markdown renderer for reports and the model card. A row
  of freely generated answers also shows the share that was cut off by the token budget, marked when it exceeds
  `TRUNCATION_FLAG` (1%: such a score measures the budget as well as the system); a row of direct answers shows
  the share the parser could not read (a direct answer is read in its first tokens, so being cut off does not
  cost it the score: that share is a diagnostic); a row of judged answers the share the judge gave no verdict
  on; and every such row the mean number of new tokens.

Results may be `scar_moe.eval.benchmarks.Result` objects or plain dicts with the same fields (as loaded from JSON).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from statistics import NormalDist
from typing import Any

__all__ = [
    "TRUNCATION_FLAG",
    "Flagged",
    "auroc",
    "compare",
    "comparison_rows",
    "generation_facts",
    "mcnemar",
    "paired_bootstrap",
    "summary_row",
    "table",
    "wilson",
]

TRUNCATION_FLAG = 0.01  # a result whose answers are cut off more often than this is marked in every table
FLAG_MARK = "⚠"


class Flagged(float):
    """A number that `table` renders with a warning mark (a truncation rate above `TRUNCATION_FLAG`)."""

    __slots__ = ()


def _z(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval `(low, high)` for `successes` out of `total` trials; `(0.0, 1.0)` when `total == 0`."""
    if total < 0 or not 0 <= successes <= total:
        raise ValueError(f"need 0 <= successes <= total, got {successes} / {total}")
    if total == 0:
        return 0.0, 1.0
    z = _z(confidence)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    # the bounds are exactly 0 / 1 at the extremes; rounding must not push them outside [0, 1]
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


def mcnemar(only_a: int, only_b: int, *, mid_p: bool = False) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs.

    only_a: items system A got right and system B got wrong; only_b: the reverse. Under the null hypothesis each
    discordant pair goes either way with probability 1/2, so the p-value is the two-sided binomial tail
    `min(1, 2 * P(X <= min(only_a, only_b)))`, `X ~ Binomial(only_a + only_b, 1/2)` (computed in exact integer
    arithmetic). `mid_p=True` subtracts the point probability of the observed count (less conservative).
    """
    if only_a < 0 or only_b < 0:
        raise ValueError("discordant counts must not be negative")
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1))
    numerator = 2 * tail - (math.comb(n, k) if mid_p else 0)
    return min(1.0, numerator / 2**n)


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap of `mean(scores_a) - mean(scores_b)` over items (resampled with replacement, seeded).

    Returns `diff` (observed difference), `low` / `high` (percentile interval), `p` (two-sided: twice the smaller
    share of resampled differences on either side of zero, with the usual +1 correction) and `n_boot`.
    """
    import numpy as np

    if len(scores_a) != len(scores_b):
        raise ValueError(f"paired scores need equal lengths, got {len(scores_a)} and {len(scores_b)}")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    alpha = 1.0 - confidence
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    delta = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n = delta.shape[0]
    if n == 0:
        return {"diff": 0.0, "low": 0.0, "high": 0.0, "p": 1.0, "n_boot": float(n_boot)}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    step = max(1, min(n_boot, 4_000_000 // n))  # bounded memory: at most ~4M indices at a time
    for start in range(0, n_boot, step):
        rows = min(step, n_boot - start)
        means[start : start + rows] = delta[rng.integers(0, n, size=(rows, n))].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    below, above = int((means <= 0).sum()), int((means >= 0).sum())
    p = min(1.0, 2.0 * (min(below, above) + 1) / (n_boot + 1))
    return {"diff": float(delta.mean()), "low": float(low), "high": float(high), "p": float(p), "n_boot": float(n_boot)}


def auroc(scores: Sequence[float], labels: Sequence[Any]) -> float:
    """Area under the ROC curve of `scores` for the positive `labels`: the probability that a positive item has a
    higher score than a negative one, ties counting one half. NaN when a class is empty or a score is NaN."""
    if len(scores) != len(labels):
        raise ValueError(f"need one label per score, got {len(scores)} scores and {len(labels)} labels")
    values = [float(score) for score in scores]
    if any(math.isnan(value) for value in values):
        return float("nan")
    positives = sum(1 for label in labels if label)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    order = sorted(range(len(values)), key=values.__getitem__)
    rank_sum, start = 0.0, 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        rank = (start + stop) / 2.0 + 1.0  # average rank of the tie group, 1-based
        rank_sum += rank * sum(1 for position in range(start, stop + 1) if labels[order[position]])
        start = stop + 1
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


# ---------------------------------------------------------------------------------------------- results
def _field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _score(result: Any, metric: str | None) -> float:
    if metric is None or metric == "correct":
        return float(bool(_field(result, "correct")))
    metrics = _field(result, "metrics") or {}
    if metric not in metrics:
        raise KeyError(f"result {_field(result, 'id')!r} has no metric {metric!r} (it has {sorted(metrics)})")
    return float(metrics[metric])


def _by_id(results: Iterable[Any], label: str) -> dict[str, Any]:
    indexed: dict[str, Any] = {}
    for result in results:
        key = _field(result, "id")
        if key is None:
            raise ValueError(f"a result of {label} has no id")
        if key in indexed:
            raise ValueError(f"{label} has two results for item {key!r}")
        indexed[key] = result
    return indexed


def _name(results: Sequence[Any], fallback: str) -> str:
    names = {_field(result, "system") for result in results} - {None}
    return names.pop() if len(names) == 1 else fallback


def compare(
    results_a: Sequence[Any],
    results_b: Sequence[Any],
    *,
    metric: str | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    strict: bool = True,
) -> dict[str, Any]:
    """Paired comparison of two systems on the same items (matched by `id`).

    metric: `None` compares the binary `correct` field; a name compares `result.metrics[name]` (e.g. `"mc2"`).
    strict: both lists must cover exactly the same items; otherwise the common items are compared.

    Returns a dict with `n`, `a` / `b` (name, mean, and for 0/1 scores the count and Wilson interval), `diff`
    (`a - b`), `ci` (paired bootstrap percentile interval of the difference), `p_bootstrap`, and for 0/1 scores
    `only_a`, `only_b`, `both`, `neither` and the exact `p_mcnemar` (`None` for non-binary metrics).
    """
    a, b = _by_id(results_a, "results_a"), _by_id(results_b, "results_b")
    if strict and a.keys() != b.keys():
        missing = sorted(a.keys() ^ b.keys())
        raise ValueError(f"the two systems were not run on the same items ({len(missing)} differ, e.g. {missing[:3]})")
    ids = [key for key in a if key in b]
    xs = [_score(a[key], metric) for key in ids]
    ys = [_score(b[key], metric) for key in ids]
    n = len(ids)
    binary = all(value in (0.0, 1.0) for value in xs) and all(value in (0.0, 1.0) for value in ys)

    def side(scores: list[float], results: Sequence[Any], fallback: str) -> dict[str, Any]:
        row: dict[str, Any] = {"name": _name(results, fallback), "mean": sum(scores) / n if n else 0.0}
        if binary:
            row["correct"] = int(sum(scores))
            row["ci"] = wilson(row["correct"], n, confidence)
        return row

    boot = paired_bootstrap(xs, ys, n_boot=n_boot, seed=seed, confidence=confidence)
    out: dict[str, Any] = {
        "metric": metric or "correct",
        "n": n,
        "a": side(xs, results_a, "a"),
        "b": side(ys, results_b, "b"),
        "diff": boot["diff"],
        "ci": (boot["low"], boot["high"]),
        "p_bootstrap": boot["p"],
        "confidence": confidence,
        "p_mcnemar": None,
    }
    if binary:
        only_a = sum(1 for x, y in zip(xs, ys) if x > y)
        only_b = sum(1 for x, y in zip(xs, ys) if y > x)
        both = sum(1 for x, y in zip(xs, ys) if x == y == 1.0)
        out.update(
            only_a=only_a,
            only_b=only_b,
            both=both,
            neither=n - only_a - only_b - both,
            p_mcnemar=mcnemar(only_a, only_b),
        )
    return out


def generation_facts(results: Sequence[Any]) -> dict[str, Any]:
    """What the stored details say about generated answers (keys are present only when the results carry them).

    truncated / truncated_rate: answers that used the whole token budget, and their share.
    truncation_flag:            the share exceeds `TRUNCATION_FLAG` on a track where a cut-off answer loses its
                                score. Never set for the direct protocol: a direct answer is read in its first
                                tokens and may go on after them.
    unparsed / unparsed_rate:   answers the parser of a direct track could not read.
    strict / strict_rate:       direct tracks: answers that are right *and* ended within the budget (the score
                                itself only asks for the first; the difference is the right answers that ran on).
    unjudged / unjudged_rate:   abstention: responses the judge gave no verdict on (they have no decision).
    mean_new_tokens:            new tokens per item (reasoning included when the effort is not off).
    mean_think_tokens:          reasoning tokens per item.
    escalated / escalated_rate: items an `EscalatingSystem` answered at the higher effort.
    """
    details = [_field(result, "details") or {} for result in results]
    facts: dict[str, Any] = {}
    n = len(details)
    if not n:
        return facts
    for key in ("truncated", "unparsed", "unjudged", "escalated"):
        if any(key in found for found in details):
            count = sum(bool(found.get(key)) for found in details)
            facts[key], facts[f"{key}_rate"] = count, count / n
    if "truncated_rate" in facts:
        direct = all(_field(result, "protocol") == "direct" for result in results)
        facts["truncation_flag"] = not direct and facts["truncated_rate"] > TRUNCATION_FLAG
    strict = [(_field(result, "metrics") or {}).get("strict") for result in results]
    if all(value is not None for value in strict):
        facts["strict"] = int(sum(bool(value) for value in strict))
        facts["strict_rate"] = facts["strict"] / n
    for key in ("new_tokens", "think_tokens"):
        values = [found[key] for found in details if isinstance(found.get(key), (int, float))]
        if values:
            facts[f"mean_{key}"] = sum(values) / len(values)
    return facts


def summary_row(
    results: Sequence[Any], *, metric: str | None = None, confidence: float = 0.95, **labels: Any
) -> dict[str, Any]:
    """One table row for one system on one benchmark: labels first, then `n`, the mean score in percent and, for
    0/1 scores, its Wilson interval in percent. Then, where the results carry them: `Unparsed (%)` (direct
    tracks), `Unjudged (%)` (abstention), `Cut off (%)` (free generation, marked above `TRUNCATION_FLAG`; not
    shown for direct answers, where it does not touch the score) and `New tokens` (mean per item). Feed a list of
    these to `table`."""
    scores = [_score(result, metric) for result in results]
    n = len(scores)
    row: dict[str, Any] = {"System": _name(results, "?"), **labels, "n": n}
    row["Score (%)"] = 100.0 * sum(scores) / n if n else None
    if n and all(value in (0.0, 1.0) for value in scores):
        low, high = wilson(int(sum(scores)), n, confidence)
        row[f"{round(confidence * 100)}% CI"] = (100.0 * low, 100.0 * high)
    facts = generation_facts(results)
    if "unparsed_rate" in facts:
        row["Unparsed (%)"] = 100.0 * facts["unparsed_rate"]
    if "unjudged_rate" in facts:
        row["Unjudged (%)"] = 100.0 * facts["unjudged_rate"]
    direct = n and all(_field(result, "protocol") == "direct" for result in results)
    if "truncated_rate" in facts and not direct:
        rate = 100.0 * facts["truncated_rate"]
        row["Cut off (%)"] = Flagged(rate) if facts["truncation_flag"] else rate
    if "mean_new_tokens" in facts:
        row["New tokens"] = facts["mean_new_tokens"]
    return row


def comparison_rows(
    results_by_system: Mapping[str, Sequence[Any]],
    baseline: str | None = None,
    *,
    metric: str | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    **labels: Any,
) -> list[dict[str, Any]]:
    """Table rows for several systems on the same items: score, interval, and the paired difference to `baseline`.

    results_by_system: `{system name: results}` in display order; `baseline` defaults to the first one.
    Every row has the columns of `summary_row`; the other systems additionally get `Δ (pp)` (their score minus
    the baseline's, in percentage points), its paired-bootstrap interval `Δ CI`, and the exact McNemar p-value
    `p` (the bootstrap p-value for non-binary metrics). Pass the result to `table`.
    """
    names = list(results_by_system)
    if not names:
        return []
    baseline = names[0] if baseline is None else baseline
    if baseline not in results_by_system:
        raise KeyError(f"baseline {baseline!r} is not among the systems {names}")
    level = f"{round(confidence * 100)}% CI"
    rows = []
    for name in names:
        row = {**summary_row(results_by_system[name], metric=metric, confidence=confidence, **labels), "System": name}
        if name != baseline:
            paired = compare(
                results_by_system[name],
                results_by_system[baseline],
                metric=metric,
                n_boot=n_boot,
                seed=seed,
                confidence=confidence,
            )
            row["Δ (pp)"] = 100.0 * paired["diff"]
            row[f"Δ {level}"] = (100.0 * paired["ci"][0], 100.0 * paired["ci"][1])
            row["p"] = paired["p_mcnemar"] if paired["p_mcnemar"] is not None else paired["p_bootstrap"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- rendering
def _cell(value: Any, digits: int) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        return f"{value:.{digits}f} {FLAG_MARK}" if isinstance(value, Flagged) else f"{value:.{digits}f}"
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        joiner = " to " if min(value) < 0 else "–"  # "-4.2–1.3" would read as three numbers
        return f"{_cell(value[0], digits)}{joiner}{_cell(value[1], digits)}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
    *,
    digits: int = 1,
    formats: Mapping[str, int] | None = None,
) -> str:
    """Markdown table from a list of dict rows.

    columns: column order (default: keys in order of first appearance across the rows).
    digits:  decimals for floats; `formats` overrides it per column (e.g. `{"p": 3}`).
    Numbers are right-aligned, `None` / NaN become "—", a `(low, high)` pair renders as "low–high" ("low to high"
    when a bound is negative), a `Flagged` number gets a warning mark.
    """
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    columns = list(columns)
    if not columns:
        return ""
    formats = dict(formats or {})

    def numeric(column: str) -> bool:
        values = [row.get(column) for row in rows if row.get(column) is not None]
        return bool(values) and all(
            (isinstance(v, (int, float)) and not isinstance(v, bool))
            or (isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v))
            for v in values
        )

    header = "| " + " | ".join(str(column).replace("|", "\\|") for column in columns) + " |"
    rule = "|" + "|".join("---:" if numeric(column) else "---" for column in columns) + "|"
    body = [
        "| " + " | ".join(_cell(row.get(column), formats.get(column, digits)) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, rule, *body])
