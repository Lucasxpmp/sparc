#!/usr/bin/env bash
# Usage:
#   ./profile_app.sh [nsys|ncu|both] "<run_args>"
#
# Examples:
#   ./profile_app.sh nsys "input_file.txt -p -s"
#   ./profile_app.sh ncu  "input_file.txt -p -s"

MODE=${1:-nsys}
RUN_ARGS=${2:-"input_file.txt -p -s"}
RESULTS="nsight_results"
mkdir -p "$RESULTS"

if [ "$MODE" = "nsys" ] || [ "$MODE" = "both" ]; then
  echo "=== Nsight Systems (timeline, bandwidth, API trace) ==="
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --output="$RESULTS/nsys_%p" \
    --force-overwrite=true \
    ./sparc_cuda $RUN_ARGS
  echo ""
  echo "Done. View with: nsys-ui $RESULTS/nsys_*.nsys-rep"
  echo ""
fi

if [ "$MODE" = "ncu" ] || [ "$MODE" = "both" ]; then
  echo "=== Nsight Compute (per-kernel metrics) ==="
  ncu --set basic \
    --target-processes=all \
    --launch-count=20 \
    --export="$RESULTS/ncu_%p" \
    --force-overwrite \
    ./sparc_cuda $RUN_ARGS
  echo ""
  echo "Done. View with: ncu-ui $RESULTS/ncu_*.ncu-rep"
  echo ""
fi

echo "=== All results in $RESULTS/ ==="
