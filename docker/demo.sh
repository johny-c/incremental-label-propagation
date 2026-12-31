#!/bin/sh
# Table II of the paper (KITTI features, theta 1.0), one split per label ratio,
# plus a recomputation of the k-nn error with our own code. About 4 to 6 minutes.
set -eu
out=${OUT_DIR:-$(mktemp -d)}
export OUT_DIR="$out"
rm -f "$out"/demo_kitti_features_*
for ratio in 0.05 0.10 0.20; do
  python -W ignore docker/run_experiment.py --ratio "$ratio" --theta 1.0 --tag demo | grep '^\[run\]'
done
status=0
python docker/check_results.py --offline "$out/demo_kitti_features_L800_th1.0_kl3_ku3_s0.npz" \
  | grep '^\[check\]' || status=1
python docker/check_demo.py "$out" || status=1
if [ "$status" = 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$status"
