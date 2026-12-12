#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013
PY=/root/miniconda3/envs/sim311/bin/python
$PY - <<'PYEOF'
D="/root/autodl-tmp/qll/issue1013"
s=open(D+"/hd_render_1013.py").read()
s=s.replace('    cams = {"front_3q":','    _n = list(env.render_cams)\n    print("render cams", _n, flush=True)\n    cams = {_n[0]:').replace('            "side": (key','            _n[-1]: (key')
open(D+"/hd_render_1013b.py","w").write(s)
PYEOF
grep -c "_n\[" $D/hd_render_1013b.py
sed 's/hd_render_1013.py/hd_render_1013b.py/' $D/run_render_probe.sh > $D/run_render_probe_b.sh
rm -rf $D/runs/render2/vid
bash $D/run_render_probe_b.sh $D/runs/render2/h/trace.pt $D/runs/render2/vid --pick 0,1,2 > $D/runs/render2/vid.log 2>&1
echo done > $D/runs/render2/done
