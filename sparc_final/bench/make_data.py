#!/usr/bin/env python3
# usage: bench/make_data.py [results_dir] [data_dir]
# Collects the CSVs written by bench/study.sh (results/serial, multicore_t<T>, mpi, gpu, mempool_cpu, mempool_gpu) into the files read by bench/plot.py.
import csv
import glob
import os
import re
import shutil
import sys

raw = sys.argv[1] if len(sys.argv) > 1 else "results"
out = sys.argv[2] if len(sys.argv) > 2 else "data"
os.makedirs(os.path.join(out, "curves"), exist_ok=True)


def rows(name):
    p = os.path.join(raw, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def write(name, rs):
    if not rs:
        return
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
        w.writeheader()
        w.writerows(rs)
    print("wrote", name, len(rs), "rows")


write("cpu_serial.csv", rows("serial/cpu.csv"))
write("gpu.csv", rows("gpu/gpu.csv"))
write("mpi.csv", rows("mpi/mpi.csv"))
write("mempool_cpu.csv", rows("mempool_cpu/mempool.csv"))
write("mempool_gpu.csv", rows("mempool_gpu/mempool.csv"))

mc = []
for d in sorted(
    glob.glob(os.path.join(raw, "multicore_t*")),
    key=lambda d: int(re.sub(r"\D", "", os.path.basename(d))),
):
    t = int(re.sub(r"\D", "", os.path.basename(d)))
    for r in rows(os.path.join(os.path.basename(d), "cpu.csv")):
        r["threads"] = t
        mc.append(r)
write("multicore.csv", mc)

for d in ("serial", "gpu"):
    for fn in glob.glob(os.path.join(raw, d, "curves", "*_N1000000_*")):
        shutil.copy(fn, os.path.join(out, "curves"))
for d, name in (("serial", "machine_cpu.txt"), ("gpu", "machine_gpu.txt")):
    src = glob.glob(os.path.join(raw, d, "machine_*.txt"))
    if src:
        shutil.copy(src[0], os.path.join(out, name))
