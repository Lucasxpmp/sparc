#!/usr/bin/env bash
# usage: bench/study.sh <suite> <binary> [outdir]
#   suite: gpu | cpu | mpi | mempool
# env:   NLIST="..." (particle counts)  TEND=1.0  CURVE_N="100000 1000000"  MPIRUN=mpirun  NPLIST="1 2 4 8"
#        CFGS="fp64:native fp32:kahan ..." (precision:accum pairs, replaces the suite default)
set -u
suite=${1:?suite: gpu|cpu|mpi|mempool}
bin=$(realpath "${2:?binary}")
out=$(realpath -m "${3:-results}")
root=$(realpath "$(dirname "$0")/..")
template=${TEMPLATE:-$root/input_file.txt}
tend=${TEND:-1.0}
curve_n=${CURVE_N:-"100000 1000000"}
mpirun_cmd=${MPIRUN:-mpirun}

mkdir -p "$out/curves" "$out/work"
csv="$out/$suite.csv"
if [ ! -f "$csv" ]; then
  echo "suite,np,N,precision,accum,mempool,tend,total_s,init_energy,final_err_pct,max_r2_final,pool_peak_mb,r2_s,range_s,hist_s,place_s,exchange_s,sort_s,field_s,advance_s,energy_s" >"$csv"
fi
{
  date -u +%FT%TZ
  git -C "$root" rev-parse --short HEAD 2>/dev/null
  lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|L3"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
} >"$out/machine_$suite.txt"

cfgs() { echo "${CFGS:-$*}"; }

phase() { awk -v p="$1" '/phase times/ {f=1; next} f && $1==p {print $3}' "$2" | head -1; }

run_case() {
  local np=$1 N=$2 prec=$3 acc=$4 mp=$5
  local w="$out/work/$suite"
  rm -rf "$w"
  mkdir -p "$w"
  (
    cd "$w" || exit 1
    sed -e "s/^N = [0-9]*/N = $N/" -e "s/^tend = [0-9.]*/tend = $tend/" "$template" >in.txt
    if [ "$np" -gt 1 ] || [ "${USE_MPIRUN:-0}" = 1 ]; then
      SPARC_PROF=1 $mpirun_cmd ${MPIRUN_OPTS:-} -np "$np" "$bin" in.txt -s --precision="$prec" --accum="$acc" --mempool="$mp" >log.txt 2>&1
    else
      SPARC_PROF=1 "$bin" in.txt -s --precision="$prec" --accum="$acc" --mempool="$mp" >log.txt 2>&1
    fi
  )
  local log="$w/log.txt"
  local total init err peak mr2
  total=$(grep "Total run time" "$log" | awk '{print $4}')
  init=$(grep "Initial energy" "$log" | awk '{print $3}')
  err=$(grep "Energy error" "$log" | tail -1 | sed 's/.*Energy error: *\([0-9.eE+-]*\) %.*/\1/')
  peak=$(sed -n 's/.*peak \([0-9]*\) MB.*/\1/p' "$log" | head -1)
  mr2=$(tail -1 "$w/output/simulation_output_electron.txt" 2>/dev/null | cut -d, -f3 | tr -d ' ')
  echo "$suite,$np,$N,$prec,$acc,$mp,$tend,${total:-NA},${init:-NA},${err:-NA},${mr2:-NA},${peak:-NA},$(phase r2 "$log"),$(phase range "$log"),$(phase hist "$log"),$(phase place "$log"),$(phase exchange "$log"),$(phase sort "$log"),$(phase field "$log"),$(phase advance "$log"),$(phase energy "$log")" >>"$csv"
  echo "[$suite] np=$np N=$N $prec/$acc mempool=$mp -> ${total:-FAILED} s, err ${err:-NA} %"
  for c in $curve_n; do
    if [ "$c" = "$N" ] && [ -f "$w/output/simulation_output_electron.txt" ]; then
      cp "$w/output/simulation_output_electron.txt" "$out/curves/${suite}_N${N}_${prec}_${acc}_np${np}_mp${mp}_electron.csv"
      cp "$w/output/simulation_output_proton.txt" "$out/curves/${suite}_N${N}_${prec}_${acc}_np${np}_mp${mp}_proton.csv" 2>/dev/null
    fi
  done
}

case "$suite" in
gpu)
  for N in ${NLIST:-10000 100000 1000000 10000000}; do
    for cfg in $(cfgs fp64:native fp32:native fp32:kahan fp32:df bf16:kahan); do
      run_case 1 "$N" "${cfg%%:*}" "${cfg##*:}" on
    done
  done
  ;;
cpu)
  for N in ${NLIST:-10000 100000 1000000}; do
    for cfg in $(cfgs fp64:native fp64:kahan fp64:df fp32:native fp32:kahan fp32:df bf16:kahan); do
      run_case 1 "$N" "${cfg%%:*}" "${cfg##*:}" on
    done
  done
  ;;
mpi)
  for N in ${NLIST:-100000 1000000}; do
    for cfg in $(cfgs fp64:native fp32:kahan); do
      for np in ${NPLIST:-1 2 4 8}; do USE_MPIRUN=1 run_case "$np" "$N" "${cfg%%:*}" "${cfg##*:}" on; done
    done
  done
  ;;
mempool)
  for N in ${NLIST:-100000 1000000}; do
    for cfg in $(cfgs fp64:native fp32:kahan); do
      for mp in on off; do run_case 1 "$N" "${cfg%%:*}" "${cfg##*:}" "$mp"; done
    done
  done
  ;;
*)
  echo "unknown suite $suite"
  exit 1
  ;;
esac
echo "done: $csv"
