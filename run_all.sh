#!/usr/bin/env bash
# Runs the complete study: 8 GPU workers (wavelet activations) + 4 CPU workers (the others)
# share one job queue. The stored runs were made mostly this way (some wavelet runs on extra CPU
# workers, 5 tanh runs on the GPU); the device of every run is in results/all_results.csv (column device).
# Safe to re-run: finished jobs are skipped. Stale locks of killed workers
# must be cleared (results/_locks) before restarting.
cd "$(dirname "$0")"
mkdir -p results
for i in 1 2 3 4 5 6 7 8; do
  python -m wirep.worker --device cuda --threads 1 --skip-light --name gpu$i &
done
for i in 1 2 3 4; do
  python -m wirep.worker --device cpu --threads 4 --light-only --name cpu$i &
done
wait
echo "ALL WORKERS FINISHED"
