#!/usr/bin/env python3
"""
Preprocess k6 load test metrics + Kubernetes system metrics into a single training dataset.

Merging strategy:
- k6 results are in "long" format: (metric_name, timestamp, metric_value, ...)
- We convert k6 metrics into per-timestamp features by aggregating:
  - requests: sum(http_reqs)
  - response_time_ms: mean(http_req_duration) * 1000
- Kubernetes metrics already contain pod/node metrics; we aggregate per-timestamp:
  - node_cpu_millicores: mean(node_cpu) across nodes
  - pod_cpu_millicores: sum(mean(pod_cpu) across unique pods)
  - pod_mem_mi: sum(mean(pod_mem) across unique pods)
  - replicas: max(hpa_replicas)
- Finally, we inner-join on rounded bucket timestamps (see BUCKET_SIZE_SECONDS below).

CLI: `--input-dir` + `--output-csv` for auto-discovery, or `--k6-csv` + `--system-csv` for one explicit pair
(e.g. test exports or `k6_results_week.csv`).

Output columns (7 total):
- timestamp (epoch seconds, integer)
- requests
- response_time_ms
- node_cpu_millicores
- pod_cpu_millicores
- pod_mem_mi
- replicas
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RUN_RE = re.compile(r"^k6_results_run(\d+)\.csv$")

# --- defaults (edit here) ---
BUCKET_SIZE_SECONDS = 5
K6_SCENARIO_FILTER: Optional[str] = None  # e.g. "baseline"; None = all scenarios
RUN_IDS: Optional[List[str]] = None  # e.g. ["001"]; None = all runs in input-dir


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def round_epoch(epoch_seconds: int, bucket_size_seconds: int) -> int:
    # Rounds to nearest bucket, using integer arithmetic.
    half = bucket_size_seconds // 2
    return ((epoch_seconds + half) // bucket_size_seconds) * bucket_size_seconds


def parse_cpu_to_millicores(s: str) -> float:
    """
    Examples observed in this repo:
      - '247m' -> 247
      - '0m' -> 0
      - '1m' -> 1
    """
    s = (s or "").strip()
    if not s:
        return 0.0

    if s.endswith("m"):
        return float(s[:-1])
    if s.endswith("n"):
        # nano-cores -> millicores: 1 millicore = 1e6 nanocores
        return float(s[:-1]) / 1e6
    if s.endswith("%"):
        # Not expected for CPU fields we use; best-effort fallback:
        return float(s[:-1])  # keep as "percent" numeric; downstream can learn a scale.

    # Assume it's cores (e.g., '0.25' cores). Convert to millicores.
    return float(s) * 1000.0


def parse_mem_to_mi(s: str) -> float:
    # Examples observed in this repo:
    #  - '2458Mi' -> 2458
    #  - '52Mi' -> 52
    s = (s or "").strip()
    if not s:
        return 0.0
    if s.endswith("Mi"):
        return float(s[:-2])
    if s.endswith("Gi"):
        return float(s[:-2]) * 1024.0
    if s.endswith("Ki"):
        return float(s[:-2]) / 1024.0
    # Best-effort fallback: treat as Mi if unit missing.
    return float(s)


def parse_iso_timestamp_to_epoch_seconds(s: str) -> Optional[int]:
    # Observed format in system_metrics_run*.csv:
    #   2026-03-11T18:40:15-07:00
    # Also: 2026-04-24T01:30:25+00:00
    s = (s or "").strip()
    if len(s) < 19:
        return None
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    return int(d.timestamp())


def iter_k6_features(
    k6_path: Path,
    bucket_size_seconds: int,
    max_rows: Optional[int] = None,
    scenario: Optional[str] = None,
) -> Tuple[Dict[int, float], Dict[int, Tuple[float, int]]]:
    """
    Returns:
      requests_sum[bucket_ts] = sum(http_reqs)
      duration_sum_count[bucket_ts] = (sum(http_req_duration), count(http_req_duration))
    """
    wanted_metrics = {"http_reqs", "http_req_duration"}

    requests_sum: Dict[int, float] = defaultdict(float)
    duration_sum_count: Dict[int, Tuple[float, int]] = {}  # bucket -> (sum, count)

    with k6_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_metric_name = header.index("metric_name")
        idx_ts = header.index("timestamp")
        idx_metric_value = header.index("metric_value")

        idx_scenario = None
        if scenario is not None:
            idx_scenario = header.index("scenario")

        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break

            metric_name = row[idx_metric_name]
            if metric_name not in wanted_metrics:
                continue

            if idx_scenario is not None and row[idx_scenario] != scenario:
                continue

            ts_str = row[idx_ts]
            val_str = row[idx_metric_value]
            if not ts_str or not val_str:
                continue

            # k6 timestamp is epoch seconds (integer in observed data).
            ts_epoch = int(float(ts_str))
            bucket_ts = round_epoch(ts_epoch, bucket_size_seconds)
            val = float(val_str)

            if metric_name == "http_reqs":
                requests_sum[bucket_ts] += val
            else:
                s, c = duration_sum_count.get(bucket_ts, (0.0, 0))
                duration_sum_count[bucket_ts] = (s + val, c + 1)

    return requests_sum, duration_sum_count


def load_system_features(
    system_path: Path,
    bucket_size_seconds: int,
    max_rows: Optional[int] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, int]]:
    """
    Aggregates system metrics per bucket timestamp.

    Returns:
      node_cpu_millicores[bucket_ts] = mean(node_cpu) across nodes
      pod_cpu_millicores[bucket_ts] = sum(mean(pod_cpu) across unique pods)
      pod_mem_mi[bucket_ts] = sum(mean(pod_mem) across unique pods)
      replicas[bucket_ts] = max(hpa_replicas)
    """
    # Node CPU: bucket -> sum/count
    node_cpu_sum: Dict[int, float] = defaultdict(float)
    node_cpu_count: Dict[int, int] = defaultdict(int)

    # Pod CPU/Memory: (bucket, pod) -> sum/count
    pod_cpu_sum: Dict[Tuple[int, str], float] = defaultdict(float)
    pod_cpu_count: Dict[Tuple[int, str], int] = defaultdict(int)
    pod_mem_sum: Dict[Tuple[int, str], float] = defaultdict(float)
    pod_mem_count: Dict[Tuple[int, str], int] = defaultdict(int)

    replicas: Dict[int, int] = defaultdict(int)  # bucket -> max

    with system_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

        idx_ts = header.index("timestamp")
        idx_node_cpu = header.index("node_cpu")
        idx_pod = header.index("pod")
        idx_pod_cpu = header.index("pod_cpu")
        idx_pod_mem = header.index("pod_mem")
        idx_replicas = header.index("hpa_replicas")

        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break

            if idx_ts >= len(row):
                continue
            ts_epoch = parse_iso_timestamp_to_epoch_seconds(row[idx_ts])
            if ts_epoch is None:
                continue
            bucket_ts = round_epoch(ts_epoch, bucket_size_seconds)

            node_cpu = parse_cpu_to_millicores(row[idx_node_cpu])
            pod = row[idx_pod]
            pod_cpu = parse_cpu_to_millicores(row[idx_pod_cpu])
            pod_mem = parse_mem_to_mi(row[idx_pod_mem])

            node_cpu_sum[bucket_ts] += node_cpu
            node_cpu_count[bucket_ts] += 1

            pod_key = (bucket_ts, pod)
            pod_cpu_sum[pod_key] += pod_cpu
            pod_cpu_count[pod_key] += 1
            pod_mem_sum[pod_key] += pod_mem
            pod_mem_count[pod_key] += 1

            try:
                r = int(float(row[idx_replicas]))
                replicas[bucket_ts] = max(replicas[bucket_ts], r)
            except Exception:
                # If this field is empty/unparseable, skip.
                pass

    # Compute aggregated totals per bucket.
    node_cpu_millicores: Dict[int, float] = {}
    for bucket_ts, s in node_cpu_sum.items():
        c = node_cpu_count[bucket_ts]
        node_cpu_millicores[bucket_ts] = (s / c) if c else 0.0

    pod_cpu_millicores: Dict[int, float] = defaultdict(float)
    pod_mem_mi: Dict[int, float] = defaultdict(float)

    for (bucket_ts, _pod), s in pod_cpu_sum.items():
        c = pod_cpu_count[(bucket_ts, _pod)]
        avg_cpu = (s / c) if c else 0.0
        pod_cpu_millicores[bucket_ts] += avg_cpu

    for (bucket_ts, _pod), s in pod_mem_sum.items():
        c = pod_mem_count[(bucket_ts, _pod)]
        avg_mem = (s / c) if c else 0.0
        pod_mem_mi[bucket_ts] += avg_mem

    return node_cpu_millicores, pod_cpu_millicores, pod_mem_mi, replicas


def discover_run_pairs(input_dir: Path) -> List[Tuple[Path, Path]]:
    k6_paths = sorted(input_dir.glob("k6_results_run*.csv"))
    pairs: List[Tuple[Path, Path]] = []
    for k6_path in k6_paths:
        m = RUN_RE.match(k6_path.name)
        if not m:
            continue
        run_id = m.group(1)
        sys_path = input_dir / f"system_metrics_run{run_id}.csv"
        if sys_path.exists():
            pairs.append((k6_path, sys_path))
    return pairs


def preprocess(
    input_dir: Path,
    output_csv: Path,
    bucket_size_seconds: int = 5,
    scenario: Optional[str] = None,
    runs: Optional[List[str]] = None,
    max_k6_rows: Optional[int] = None,
    max_system_rows: Optional[int] = None,
    sort_by_timestamp: bool = True,
    k6_csv: Optional[Path] = None,
    system_csv: Optional[Path] = None,
) -> None:
    if (k6_csv is None) ^ (system_csv is None):
        raise SystemExit(
            "Provide both --k6-csv and --system-csv, or neither to use discover_run_pairs."
        )

    if k6_csv is not None and system_csv is not None:
        if not k6_csv.is_file():
            raise SystemExit(f"--k6-csv not found: {k6_csv}")
        if not system_csv.is_file():
            raise SystemExit(f"--system-csv not found: {system_csv}")
        run_pairs = [(k6_csv.resolve(), system_csv.resolve())]
    else:
        run_pairs = discover_run_pairs(input_dir)

        if runs is not None:
            allowed = set(runs)
            filtered: List[Tuple[Path, Path]] = []
            for k6_path, sys_path in run_pairs:
                # Extract run id from filenames: run001 -> 001
                k6_m = re.match(r"^k6_results_run(\d+)\.csv$", k6_path.name)
                if not k6_m:
                    continue
                run_id = k6_m.group(1)
                if run_id in allowed:
                    filtered.append((k6_path, sys_path))
            run_pairs = filtered

    if not run_pairs:
        raise SystemExit(f"No run pairs found in: {input_dir}")

    all_rows: List[Tuple[int, float, float, float, float, float, int]] = []
    dropped_missing_duration = 0
    dropped_missing_pod_resources = 0

    for k6_path, sys_path in run_pairs:
        print(f"[preprocess] Processing k6={k6_path.name} system={sys_path.name}")

        requests_sum, duration_sum_count = iter_k6_features(
            k6_path=k6_path,
            bucket_size_seconds=bucket_size_seconds,
            max_rows=max_k6_rows,
            scenario=scenario,
        )

        node_cpu, pod_cpu, pod_mem, replicas = load_system_features(
            system_path=sys_path,
            bucket_size_seconds=bucket_size_seconds,
            max_rows=max_system_rows,
        )

        # Inner-join on buckets present in both.
        common = sorted(set(requests_sum.keys()) & set(node_cpu.keys()))
        if not common:
            print("[preprocess] No overlapping timestamps found for this run.")
            continue

        # Convert response_time to ms.
        for bucket_ts in common:
            if bucket_ts not in duration_sum_count:
                dropped_missing_duration += 1
                continue

            req = float(requests_sum[bucket_ts])
            dur_sum, dur_count = duration_sum_count[bucket_ts]
            if dur_count == 0:
                continue
            response_time_ms = (dur_sum / dur_count) * 1000.0

            if bucket_ts not in pod_cpu or bucket_ts not in pod_mem:
                dropped_missing_pod_resources += 1
                continue

            all_rows.append(
                (
                    bucket_ts,
                    req,
                    response_time_ms,
                    float(node_cpu.get(bucket_ts, 0.0)),
                    float(pod_cpu.get(bucket_ts, 0.0)),
                    float(pod_mem.get(bucket_ts, 0.0)),
                    int(replicas.get(bucket_ts, 0)),
                )
            )

    if sort_by_timestamp:
        all_rows.sort(key=lambda r: r[0])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "timestamp",
                "requests",
                "response_time_ms",
                "node_cpu_millicores",
                "pod_cpu_millicores",
                "pod_mem_mi",
                "replicas",
            ]
        )
        writer.writerows(all_rows)

    print(f"[preprocess] Wrote {len(all_rows)} rows -> {output_csv}")
    print(
        "[preprocess] Dropped counts (approx): "
        f"missing_duration={dropped_missing_duration}, "
        f"missing_pod_resources={dropped_missing_pod_resources}"
    )


def main() -> None:
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Merge k6 + system metrics (defaults in script).")
    parser.add_argument("--input-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "data" / "training_dataset.csv",
    )
    parser.add_argument(
        "--k6-csv",
        type=Path,
        default=None,
        help="Explicit k6 long-format CSV. Requires --system-csv.",
    )
    parser.add_argument(
        "--system-csv",
        type=Path,
        default=None,
        help="Explicit system metrics CSV. Requires --k6-csv.",
    )
    args = parser.parse_args()

    preprocess(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        bucket_size_seconds=BUCKET_SIZE_SECONDS,
        scenario=K6_SCENARIO_FILTER,
        runs=RUN_IDS,
        max_k6_rows=None,
        max_system_rows=None,
        k6_csv=args.k6_csv,
        system_csv=args.system_csv,
    )


if __name__ == "__main__":
    main()

