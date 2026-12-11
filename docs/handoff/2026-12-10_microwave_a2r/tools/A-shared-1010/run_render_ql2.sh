#!/usr/bin/env bash
# panel texture check + expert videos on autodl-ql-2 (PathTracing). Usage: run_render.sh <traces.pt> <outdir>
D=/root/autodl-tmp/qll/issue1010
source /root/autodl-tmp/env_westc.sh >/dev/null 2>&1 || true
export A2R_ROOT=$D/a2r CONTACT_RL_ROOT=/root/contact_rl ROBODOJO_ASSETS_ROOT=/root/contact_rl
export ISAACLAB_ROOT=${ISAACLAB_ROOT:-/root/autodl-tmp/IsaacLab}
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VK_ICD_FILENAMES=/root/autodl-tmp/qll_cut_pvc_pipe/cfg/nvidia-egl-icd-autodl-1.json
export PATH=/root/autodl-tmp/qll/f13_tasks/task2_pour/bin:$PATH
cd $A2R_ROOT
# brown backdrop (render copy only): the series' A2R_RENDER_BG function from the F13 render copy
R=a2r/benchmark/bimanual_rl/factory/rtx_render.py
if ! grep -q "def apply_render_background" $R; then
  printf '\n\n' >> $R
  sed -n '/^def apply_render_background/,$p' /root/autodl-tmp/qll/f13_rl/a2r_coffee_brown/a2r/benchmark/contact_rl/rtx_render.py >> $R
  printf '\n\n_apply_rtx_settings = apply_rtx_settings\n\n\ndef apply_rtx_settings(*args, **kwargs):\n    info = _apply_rtx_settings(*args, **kwargs)\n    print("[backdrop]", apply_render_background(), flush=True)\n    return info\n' >> $R
fi
# a 120 m wall blocks the dome light (frames go black); keep it low (fix found by #1015)
sed -i 's/"14")), 120.0$/"14")), float(os.environ.get("A2R_BG_WALL_H", "4"))/' $R
grep -c A2R_BG_WALL_H $R
export A2R_RENDER_BG=0.36,0.24,0.15
PY=/root/miniconda3/envs/sim311/bin/python
[ -d $D/runs/panel ] || timeout 900 $PY $D/panel_render.py --usd /root/contact_rl/factory/bimanual-microwave-r1/microwave.oven.forgecad_microwave_oven.std/object.usda --out $D/runs/panel
OUT="$2"
if [ "${3:-}" = "--probe" ]; then
  exec timeout 1800 $PY $D/hd_render.py --traces "$1" --out "$OUT" --pick 0,1 --probe
fi
# few-frame lighting and framing check first: stop if the frames are too dark
timeout 1800 $PY $D/hd_render.py --traces "$1" --out "${OUT}_check" --pick 0 --probe
$PY -I -c 'import sys,glob; from PIL import Image, ImageStat
m=ImageStat.Stat(Image.open(glob.glob(sys.argv[1]+"/*_strip.png")[0]).convert("L")).mean[0]
print("[lighting] strip mean luminance", round(m,1)); sys.exit(0 if m>55 else 3)' "${OUT}_check" || exit 3
exec timeout 5000 $PY $D/hd_render.py --traces "$1" --out "$OUT" --pick ${4:-0,1}
