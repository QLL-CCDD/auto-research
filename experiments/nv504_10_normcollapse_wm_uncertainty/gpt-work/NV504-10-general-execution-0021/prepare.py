import sys,json,os,time,re,hashlib,shutil,difflib
from pathlib import Path
W=Path(__file__).resolve().parent
P=W.with_name(W.name[:-4]+'0016')
j=json.loads((W/'binding.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def old(f):
    assert sha(P/f)==j['old'][f]
    return (P/f).read_text('utf8')
def update(s):
    return s.replace('NV504-10-general-execution-0016-c26695193f',j['request']).replace('a1_76d096bb',j['attempt']).replace('17e21a3d04f84b4a3577453d8f98c74e0a7fef37693933ac9157a0b68cad8549',j['packet']).replace('1798300799','1798185600').replace('5910','5460').replace('5800','5350').replace('6100','5890').replace('6150','5940')
def emit(f,s):
    if f.endswith('.py'):compile(s,f,'exec')
    if (W/f).exists():assert (W/f).read_text('utf8')==s,f
    else:(W/f).write_bytes(s.encode())
def guard(f):
    src=old(f).splitlines(True)
    patch=(P/'transfer_guard.patch').read_text('utf8').split('+++ b/'+f+'\n')[1].split('--- a/')[0]
    cursor=0;out=[]
    for line in patch.splitlines(True):
        if line.startswith('@@'):
            pos=int(line.split('-')[1].split(',')[0])-1
            out+=src[cursor:pos];cursor=pos
        else:
            if line[0]!='+':
                assert src[cursor]==line[1:]
                cursor+=1
            if line[0]!='-':out.append(line[1:])
    return ''.join(out+src[cursor:])
s=guard('assets.py')
s=s.replace('def valid(p,t):',"""META={'hopper':'28a2dc4dfa9d152be726b7726eec5c817fa3be984f1b60393cad215625a600b6',
      'walker2d':'41e1b9a5560eaffdc414a97c2ccf004535e50a10dd1855bbb386980e10cd686b'}
def valid(p,t):""").replace('return hashlib.sha1','return sha(p)==META[t] and hashlib.sha1')
s=s.replace("            domains=['huggingface.co','hf-mirror.com','huggingface.co']\n","").replace("domain=domains[trial]","domain='huggingface.co'").replace("                if trial==1 and partial>n and name=='main_data.hdf5':\n                    domains[2]=domain\n","")
s=s.replace('                    req=urllib','''                    if n and (name=='metadata.json' or n>=TASKS[t][1]):
                        tmp.rename(Path(str(tmp)+'.bad'+str(time.time_ns())))
                        n=0
                    if time.time()+5155+110+32>=float(os.environ.get('NV_DEADLINE','inf')):
                        raise TimeoutError('preserve remaining comparison budget')
                    req=urllib''')
s=s.replace('                    if not valid(tmp,t):',"""                    if name=='main_data.hdf5' and tmp.stat().st_size<TASKS[t][1]:
                        raise IOError('short read')
                    if not valid(tmp,t):""")
emit('assets.py',s)
s=update(guard('run.py')).replace("        fetch(out['fetch'])","""        fetch(out['fetch'])
        out['verified']={t+'_'+n:sha(ROOT/(t+'_'+n)) for n in ('metadata.json','main_data.hdf5') for t in TASKS}
        if time.time()+5155+110>=float(os.environ['NV_DEADLINE']):raise TimeoutError('comparison reserve')""")
s=s.replace("    return time.process_time()+r.ru_utime+r.ru_stime","    return time.process_time()+r.ru_utime+r.ru_stime+float(os.environ.get('NV_PRIOR_CPU','0'))").replace("c+json.loads(os.environ['NV_PREP'])['cpu']>5940","c>5940")
emit('run.py',s)
emit('extract.py',update(old('extract.py')).replace("if raw.get('summary'):assert","assert"))
s=update(old('resume.py')).replace('float(os.environ[\'NV_DEADLINE\']),True','float(os.environ[\'NV_DEADLINE\'])-110,True')
emit('resume.py',s)
files='run assets preflight world diagnose calibration policy training_checkpoint resume'.split()
co=Path('experiments/common')
spec={p.name:sha(p) for p in [*(W/(f+'.py') for f in files),co/'tier1_harness.py',co/'stage0_3d_runners.py']}
s=update(old('compatible_entry.py'))
s=re.sub('^EXPECTED=.*$',lambda m:'EXPECTED='+repr(spec),s,flags=re.M)
s=s.replace('if x]))','if x and Path(x).is_absolute()]))')
s=s.replace('    rc=ck.cp.supervise_training',"""    def remaining():
        os.environ['NV_PRIOR_CPU']=str(cpu())
        return cpu()<5890 and time.time()+300<float(os.environ['NV_DEADLINE'])
    remaining()
    rc=ck.cp.supervise_training""").replace("remaining_budget=lambda:cpu()<5890 and time.time()+300<float(os.environ['NV_DEADLINE'])","remaining_budget=remaining")
emit('compatible_entry.py',s)
print('Modules',len(spec),j['attempt'])
