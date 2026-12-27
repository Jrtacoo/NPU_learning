"""Profile split/fused in separate processes, or re-read a saved pair of msprof exports."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODES = ("split", "fused")


def collect():
    output = ROOT / "profiler_output"
    output.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="rmsnorm_", dir=output))
    print(f"msprof output: {run}", flush=True)
    for mode in MODES:
        dest = run / mode
        dest.mkdir()
        subprocess.run(
            ["msprof", f"--output={dest}", "--sys-hardware-mem=on",
             "--sys-hardware-mem-freq=100", "./build/fused_rmsnorm", "--profile", mode],
            cwd=ROOT, check=True,
        )
    return run


def bandwidth(folder):
    files = list(folder.rglob("hbm_*.csv"))
    if len(files) != 1:
        raise ValueError(f"{folder}: expected one hbm_*.csv export, got {len(files)}. "
                         "Check device support, profiling permissions and msprof export.")
    # Metric=Average 是访存单元的平均值，不能和各单元的读写量重复相加。
    units = {}
    devices = set()
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            row = {k.strip(): v.strip() for k, v in record.items()}
            devices.add(row["Device_id"])
            unit = row["Metric"]
            if unit.lower() == "average":
                continue
            if not unit.isdigit() or unit in units:
                raise ValueError(f"Unexpected or duplicate HBM metric {unit} in {files[0]}")
            values = float(row["Read(MB/s)"]), float(row["Write(MB/s)"])
            if not all(math.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f"Invalid bandwidth in {files[0]}")
            units[unit] = values
    if not units or len(devices) != 1:
        raise ValueError(f"Need per-unit HBM data for one device in {files[0]}")
    read, write = (sum(v) / 1000 for v in zip(*units.values()))
    if read + write <= 0:
        raise ValueError(f"Empty HBM measurement in {files[0]}")
    return devices.pop(), set(units), read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Existing directory containing split/ and fused/")
    parser.add_argument("--peak-gbps", type=float, default=os.getenv("HBM_PEAK_GBPS"),
                        help="Device peak HBM bandwidth (decimal GB/s)")
    args = parser.parse_args()
    peak = args.peak_gbps
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        parser.error("Peak bandwidth must be positive and finite")
    run = args.report or collect()
    results = [bandwidth(run / mode) for mode in MODES]
    if results[0][:2] != results[1][:2]:
        raise ValueError("Device or HBM unit sets differ between runs")
    print("Device-wide HBM (GB/s), averaged over each profiling window")
    for mode, (_, _, read, write) in zip(MODES, results):
        util = f"{100 * (read + write) / peak:.2f}%" if peak else "N/A (set HBM_PEAK_GBPS)"
        print(f"{mode:5} read={read:.3f} write={write:.3f} total={read + write:.3f} utilization={util}")
    if peak:
        delta = sum(results[1][2:]) - sum(results[0][2:])
        print(f"Fused - split utilization: {100 * delta / peak:+.2f} percentage points")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"HBM comparison failed: {exc}")
