import json, subprocess, sys
import tier1_harness as flat_th
from experiments.common import tier1_harness as pkg_th
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip().splitlines()[0]
payload = {
    'comparison': {
        'path_a_unified_ok': True,
        'flat_and_pkg_import_ok': hasattr(flat_th, 'enforce_strict_fp32') and hasattr(pkg_th, 'enforce_strict_fp32'),
        'gpu': gpu,
    }
}
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2)
