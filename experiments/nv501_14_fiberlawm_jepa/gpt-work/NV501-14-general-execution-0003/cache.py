import pathlib,zipfile,time,hashlib,json,os
t=time.process_time()
d=pathlib.Path(__file__).resolve().parents[3]/"nv501_11_planrec_jepa"/"gpt-work"/".pip-cache"
out={}
for p in d.rglob('*.body'):
    if not zipfile.is_zipfile(p):continue
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if not n.endswith('.dist-info/WHEEL'):continue
            name=n.split('/')[0]
            if name.split('-')[0] not in 'torch sympy ogbench mujoco dm_control gymnasium absl_py glfw mpmath dm_env etils wrapt PyOpenGL farama_notifications dm_tree'.split():continue
            assert all(not pathlib.Path(x).is_absolute() and '..' not in pathlib.Path(x).parts for x in z.namelist())
            out[name]=hashlib.sha256(p.read_bytes()).hexdigest()
            z.extractall('deps')
pathlib.Path('local.tmp').write_text(json.dumps(dict(wheels=out,cpu=time.process_time()-t)),encoding='utf8')
os.replace('local.tmp','local.json')
