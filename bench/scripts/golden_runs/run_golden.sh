#!/usr/bin/env bash
# Golden-output harness: seeded runs to compare two loki builds (e.g. main vs a branch).
# Usage: run_golden.sh <loki-binary> <outdir> [backends...]   (default: cpu cuda)
# Compare two outdirs with compare_h5.py. Runs in well under 90 s on one thread.
#
# Environment:
#   GOLDEN_CASES    cases to run (default: all)
#   GOLDEN_INPUTS   outdir of an earlier run: search its series instead of
#                   simulating new ones, to keep a simulation change apart
#   PYTHONPATH      where the `loki` Python module of the same build lives
#                   (default: src/ of this checkout), for the tie case
#
# Cases (the prefix names the output files):
#   ffa   frequency FFA               ffaz  with spectral zap and masked blocks
#   ffaa  accelerated                 ffar  whitened power-law red noise
#   ffat  accelerated, time domain    ffad  accelerated, double boxcar
#   ffap  no candidates, then `publish`
#   ep    accelerated, one run        epm   4 runs
#   epj   jerk (order 3)              ept   time domain
#   epd   double boxcar               epw   width-marginalised (oup4)
#   epp   no candidates, then `publish`
#   epc   circular, clean tree on CUDA
#   epo   circular, bright source that overflows the world tree. The CUDA
#         result depends on scheduling: compare_h5.py checks invariants there.
#   tie   Taylor search whose leaves tie exactly at the trimming cutoff
#   refold  of the ffaa and epj candidates (JSON)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOKI=$(readlink -f "$1")
INPUTS=${GOLDEN_INPUTS:+$(readlink -f "$GOLDEN_INPUTS")}
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
shift 2
BACKENDS=("$@")
[ $# -eq 0 ] && BACKENDS=(cpu cuda)
ALL_CASES="ffa ffaz ffaa ffar ffat ffad ffap ep epm epj ept epd epw epp epc epo tie refold"
export PYTHONPATH=${PYTHONPATH:-$HERE/../../../src}
PYTHONPATH=$(readlink -f "$PYTHONPATH")
export OMP_NUM_THREADS=1
if [ "$INPUTS" = "$OUT" ]; then
  echo "GOLDEN_INPUTS is the output directory" >&2
  exit 2
fi
rm -rf "$OUT"
mkdir -p "$OUT"
cd "$OUT"

want() { # case
  if [ -n "${GOLDEN_CASES:-}" ]; then
    [[ " $GOLDEN_CASES " == *" $1 "* ]]
  else
    [[ " $ALL_CASES " == *" $1 "* ]]
  fi
}

simulate() { "$LOKI" -q simulate "$@"; }

if [ -n "$INPUTS" ]; then
  cp "$INPUTS"/*.tim .
else
  simulate --period 0.01 --dt 0.0001 --nsamps 65536 --snr 30 --seed 1 -o ffa.tim
  simulate --period 0.0070921985815602835 --dt 0.000064 --nsamps 32768 \
    --snr 30 --seed 1 --acc 5 -o ep.tim
  simulate --period 0.01 --dt 0.000064 --nsamps 1048576 --snr 30 --seed 2 \
    -o white.tim
  python "$HERE/golden_helpers.py" red white.tim red.tim
  rm white.tim
  simulate --period 0.007 --dt 0.000064 --nsamps 1048576 --snr 20 --ducy 0.05 \
    --seed 3 --mod circular --p-orb 200 --m-c 0.3 --psi 0.7 -o circ.tim
  simulate --period 0.007 --dt 0.000064 --nsamps 1048576 --snr 400 --ducy 0.05 \
    --seed 3 -o bright.tim
fi
python "$HERE/golden_helpers.py" envkey "$LOKI" environment_key.json

# config <case> <backend> <series> <search keys> <extra tables>
# Extra keys of [preprocessing] and [performance] come from $PRE and $PERF.
config() {
  cat > "$1_$2.toml" <<EOF2
[input]
timeseries = "$3"
[preprocessing]
${PRE:-preprocess = false}
[search]
$4
[performance]
nthreads = 1
max_process_memory_gb = 4.0
backend = "$2"
[output]
outdir = "$2"
prefix = "$1"
$5
EOF2
}

ffa() { # case backend [options...]
  "$LOKI" search ffa --config "$1_$2.toml" "${@:3}" > "$1_$2.log" 2>&1
}

ep() {
  "$LOKI" search ep --config "$1_$2.toml" --no-plan-cache "${@:3}" \
    > "$1_$2.log" 2>&1
}

FREQ=$'f_min = 99.0\nf_max = 101.0\nnbins = 64'
ACC=$'f_min = 140.0\nf_max = 142.0\nacc_min = -10.0\nacc_max = 10.0\nnbins = 32'
JERK="$ACC"$'\njerk_min = -20.0\njerk_max = 20.0'
CIRC=$'eta = 2.0\nducy_max = 0.3'
EP2=$'[ep]\nmin_pd = 0.1\nprune_poly_order = 2\nnsegments = 8'
EP3=$'[ep]\nmin_pd = 0.1\nprune_poly_order = 3\nnsegments = 8'
EP5=$'[ep]\nmin_pd = 0.1\nref_ducy = 0.05\nprune_poly_order = 5\nn_runs = 4'
orbit() { # largest companion mass
  printf '[search.orbit]\norder = "crackle"\np_orb_min_tobs = 2.0\nm_c_max = %s\nm_p_min = 1.4\n' "$1"
}

for be in "${BACKENDS[@]}"; do
  if want ffa "$be"; then
    PRE="preprocess = true" config ffa "$be" ffa.tim "$FREQ" ""
    ffa ffa "$be"
  fi
  # Threshold and birdies, a seeded noise fill, and a low block_sigma so that
  # some blocks are masked (gaps: the zap's gap passes).
  if want ffaz "$be"; then
    PRE=$'preprocess = true\nblock_sigma = 2.5\nzap_periodic = true\nzap_sigma = 5.0\nzap_whiten_bins = 101\nbirdies = [[250.0, 1.0], [1234.5, 0.05]]\nzap_mode = "noise"\nzap_seed = 7' \
      config ffaz "$be" ffa.tim "$FREQ" ""
    ffa ffaz "$be"
  fi
  if want ffar "$be"; then
    PRE=$'preprocess = true\nred_noise = "power_law"\nfilter_window = 4.0' \
      config ffar "$be" red.tim $'f_min = 99.8\nf_max = 100.2\nnbins = 64' ""
    ffa ffar "$be"
    grep -q 'red_noise whitened' "ffar_$be.log"
  fi
  # Fourier fold, default eta schedule.
  if want ffaa "$be"; then
    config ffaa "$be" ep.tim "$ACC" ""
    ffa ffaa "$be"
  fi
  if want ffat "$be"; then
    config ffat "$be" ep.tim "$ACC"$'\nuse_fourier = false' ""
    ffa ffat "$be"
  fi
  if want ffad "$be"; then
    config ffad "$be" ep.tim "$ACC"$'\nscore_mode = "double_boxcar_glrt"' ""
    ffa ffad "$be"
  fi
  if want ffap "$be"; then
    config ffap "$be" ep.tim "$ACC" ""
    ffa ffap "$be" --no-candidates
    "$LOKI" publish "$be/ffap_ffa_results.h5" --keep-spool \
      -o "$be/ffap_published.h5" >> "ffap_$be.log" 2>&1
  fi
  if want ep "$be"; then
    config ep "$be" ep.tim "$ACC" "$EP2"$'\nn_runs = 1'
    ep ep "$be"
  fi
  if want epm "$be"; then
    config epm "$be" ep.tim "$ACC" "$EP2"$'\nn_runs = 4'
    ep epm "$be"
  fi
  if want epj "$be"; then
    config epj "$be" ep.tim "$JERK" "$EP3"$'\nn_runs = 3'
    ep epj "$be"
  fi
  if want ept "$be"; then
    config ept "$be" ep.tim "$ACC"$'\nuse_fourier = false' \
      "$EP2"$'\nn_runs = 3'
    ep ept "$be"
  fi
  if want epd "$be"; then
    config epd "$be" ep.tim "$ACC"$'\nscore_mode = "double_boxcar_glrt"' \
      "$EP2"$'\nn_runs = 3'
    ep epd "$be"
  fi
  if want epw "$be"; then
    config epw "$be" ep.tim "$ACC"$'\nscore_mode = "boxcar_wlse_oup4"' \
      "$EP2"$'\nn_runs = 3'
    ep epw "$be"
  fi
  if want epp "$be"; then
    config epp "$be" ep.tim "$ACC" "$EP2"$'\nn_runs = 3'
    ep epp "$be" --no-candidates
    "$LOKI" publish "$be/epp_ep_results.h5" --keep-spool \
      -o "$be/epp_published.h5" >> "epp_$be.log" 2>&1
  fi
  if want epc "$be"; then
    config epc "$be" circ.tim \
      "$CIRC"$'\nf_min = 142.6\nf_max = 143.1\nnbins = 64' \
      "$EP5"$'\nnsegments = 64\n'"$(orbit 0.3)"
    ep epc "$be"
  fi
  if want epo "$be"; then
    config epo "$be" bright.tim \
      "$CIRC"$'\nf_min = 142.8\nf_max = 142.9\nnbins = 32' \
      "$EP5"$'\nnsegments = 128\n'"$(orbit 5.0)"
    ep epo "$be"
    grep -q 'EP tree overloads' "epo_$be.log"
  fi
  if want tie "$be"; then
    python "$HERE/golden_helpers.py" tie "$be" "$be" > "tie_$be.log" 2>&1
  fi
  if want refold "$be"; then
    "$LOKI" -q refold ep.tim --result "$be/ffaa_ffa_results.h5" --top 1 \
      --json -t 1 > "$be/refold_ffaa.json"
    "$LOKI" -q refold ep.tim --result "$be/epj_ep_results.h5" --top 2 \
      --all-widths-diag --double-diag --json -t 1 > "$be/refold_epj.json"
  fi
done
find "$OUT" -name '*.h5' | sort
