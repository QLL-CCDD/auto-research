#!/usr/bin/env bash
# one-off render of a harness trace on autodl-ql-2 (PathTracing)
set -e
D=/root/autodl-tmp/qll/issue1015
source /root/autodl-tmp/env_westc.sh >/dev/null 2>&1 || true
export A2R_ROOT=$D/a2r
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VK_ICD_FILENAMES=/root/autodl-tmp/qll_cut_pvc_pipe/cfg/nvidia-egl-icd-autodl-1.json
export PATH=/root/autodl-tmp/qll/f13_tasks/task2_pour/bin:$PATH
cd $A2R_ROOT
# report videos: single-pass crf 17 (repo default 20), render-copy only
sed -i "s/crf: int = 20,/crf: int = 17,/" a2r/benchmark/bimanual_rl/factory/render_videos.py
grep -n "crf: int" a2r/benchmark/bimanual_rl/factory/render_videos.py
# brown backdrop (render-only, no physics): the series' A2R_RENDER_BG function from the F13 render copy
R=a2r/benchmark/bimanual_rl/factory/rtx_render.py
if ! grep -q "def apply_render_background" $R; then
  printf '\n\n' >> $R
  sed -n '/^def apply_render_background/,$p' /root/autodl-tmp/qll/f13_rl/a2r_coffee_brown/a2r/benchmark/contact_rl/rtx_render.py >> $R
  printf '\n\n_apply_rtx_settings = apply_rtx_settings\n\n\ndef apply_rtx_settings(*args, **kwargs):\n    info = _apply_rtx_settings(*args, **kwargs)\n    print("[backdrop]", apply_render_background(), flush=True)\n    return info\n' >> $R
fi
# a 120 m wall blocks the dome light (frames go black); keep it low
sed -i 's/"14")), 120.0$/"14")), float(os.environ.get("A2R_BG_WALL_H", "4"))/' $R
export A2R_RENDER_BG=0.36,0.24,0.15
PY=/root/miniconda3/envs/sim311/bin/python
render() { $PY scripts/bimanual_rl.py render --spec cooperative/press_microwave_start --traces $D/runs/gate2_traces.pt \
  --width 960 --height 720 --glass_render pathtracing --pt_spp 24 "$@"; }
OUT=$D/runs/${1:-render1}
# few-frame lighting check first: stop if the frames are too dark
render --stride 60 --out ${OUT}_check
$PY -I -c 'import sys,glob; from PIL import Image, ImageStat
m=ImageStat.Stat(Image.open(sorted(glob.glob(sys.argv[1]+"/strip_nominal*.png"))[0]).convert("L")).mean[0]
print("[lighting] strip mean luminance", round(m,1)); sys.exit(0 if m>55 else 3)' ${OUT}_check
render --out $OUT
