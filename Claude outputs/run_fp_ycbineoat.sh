#!/usr/bin/env bash
# FoundationPose model-based tracking on YCBInEOAT: data prep -> sanity check -> accuracy runs -> timing run.
# Run from the FoundationPose repo root inside tmux, with the foundationpose env active:
#   bash run_fp_ycbineoat.sh            # all steps
#   STEPS="sanity" bash run_fp_ycbineoat.sh
set -eo pipefail

DATA=${DATA:-$HOME/datasets/YCBInEOAT}
MODELS_ROOT=${MODELS_ROOT:-$HOME/datasets/ycb_models}
MODELS=${MODELS:-$MODELS_ROOT/YCB_models_with_ply/CADmodels}
OUT=${OUT:-out/ycbineoat}
STEPS=${STEPS:-"data models sanity accuracy timing summary"}
URL=https://archive.cs.rutgers.edu/archive/a/2020/pracsys/Bowen/iros2020/YCBInEOAT
VIDEOS="bleach0 bleach_hard_00_03_chaitanya cracker_box_reorient cracker_box_yalehand0 mustard0 mustard_easy_00_02 sugar_box1 sugar_box_yalehand0 tomato_soup_can_yalehand0"
mkdir -p "$OUT/logs"
has() { [[ " $STEPS " == *" $1 "* ]]; }

# 1) YCBInEOAT videos (~22 GB of tar.gz)
if has data; then
  mkdir -p "$DATA"
  for v in $VIDEOS; do
    if [ -d "$DATA/$v/rgb" ]; then echo "[data] $v ok"; continue; fi
    wget -c -q --show-progress -O "$DATA/$v.tar.gz" "$URL/$v.tar.gz"
    tar -xzf "$DATA/$v.tar.gz" -C "$DATA"
    [ -d "$DATA/$v/rgb" ] || { echo "[data] unexpected layout after extracting $v.tar.gz:"; ls "$DATA"; exit 1; }
  done
fi

# 2) Object models, then check they share the frame of the demo mustard mesh (known to match YCBInEOAT GT)
if has models; then
  if [ ! -d "$MODELS" ]; then
    mkdir -p "$MODELS_ROOT"
    wget -c -q --show-progress -O "$MODELS_ROOT/YCB_models_with_ply.zip" \
      https://archive.cs.rutgers.edu/pracsys/se3_tracknet/YCB_models_with_ply.zip
    (cd "$MODELS_ROOT" && unzip -q -o YCB_models_with_ply.zip)
  fi
  python - "$MODELS" <<'EOF'
import sys, os, numpy as np, trimesh
models = sys.argv[1]
for ob in ['003_cracker_box', '004_sugar_box', '005_tomato_soup_can', '006_mustard_bottle', '021_bleach_cleanser']:
    print(ob, sorted(os.listdir(f'{models}/{ob}')))
ref = trimesh.load('demo_data/mustard0/mesh/textured_simple.obj', force='mesh')
for fn in ['textured_simple.obj', 'textured.obj', 'textured.ply']:
    f = f'{models}/006_mustard_bottle/{fn}'
    if os.path.exists(f):
        m = trimesh.load(f, force='mesh'); break
d = np.abs(m.bounds - ref.bounds).max()
print(f'[models] mustard bounds diff vs demo mesh: {d*1000:.2f} mm  ({f})')
sys.exit(0 if d < 2e-3 else 'models are in a different frame from the demo mesh: do not use them')
EOF
fi

run() {  # gpu init iter tag [extra args]
  local gpu=$1 init=$2 it=$3 tag=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu python run_ycbineoat_tracking.py --data_dir "$DATA" --models_dir "$MODELS" \
    --init "$init" --track_refine_iter "$it" --out_dir "$OUT/$tag" "$@" > "$OUT/logs/$tag.log" 2>&1
}

# 3) Sanity: one video, GT init. Expect ADD-S around 95+.
if has sanity; then
  run 0 gt 2 sanity_mustard0 --videos mustard0
  grep -E "mustard0 " "$OUT/logs/sanity_mustard0.log"
fi

# 4) Accuracy: 4 settings in parallel, one per GPU (latency from these runs is NOT reported)
if has accuracy; then
  run 0 gt 1 gt_it1 & run 1 gt 2 gt_it2 & run 2 register 1 est_it1 & run 3 register 2 est_it2 &
  wait
fi

# 5) Timing: alone on the machine (check nvidia-smi / top first), GT init, both iteration counts
if has timing; then
  for it in 1 2; do run 0 gt $it timing_it$it; done
fi

# 6) Summary table
if has summary; then
  python - "$OUT" <<'EOF'
import sys, json, glob, os
out = sys.argv[1]
print(f"{'run':14s} {'ADD':>6s} {'ADD-S':>6s} {'ms':>7s} {'FPS':>6s}  gpu")
for f in sorted(glob.glob(f'{out}/*/summary.json')):
    s = json.load(open(f)); t = s['tracking_latency_ms']
    print(f"{os.path.basename(os.path.dirname(f)):14s} {s['all_frames']['ADD']:6.2f} {s['all_frames']['ADD-S']:6.2f} "
          f"{t['mean']:7.1f} {t['fps']:6.1f}  {s['gpu']}")
print('paper (RTX 3090): GT init 93.09 / 96.42, est init 93.22 / 96.40, ~32 Hz')
EOF
fi
