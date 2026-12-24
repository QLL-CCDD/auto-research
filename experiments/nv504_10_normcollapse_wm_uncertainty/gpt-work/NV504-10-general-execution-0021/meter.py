import ctypes,subprocess,sys,time,json,os
from pathlib import Path
from assets import ROOT,write
tag=sys.argv[1]
t=time.monotonic()
p=subprocess.Popen(sys.argv[2:])
rc=p.wait()
u,k,b,e=[ctypes.c_ulonglong() for _ in range(4)]
assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(p._handle)),*[ctypes.byref(v) for v in (b,e,k,u)])
rec=dict(cmd=sys.argv[2:],rc=rc,wall=time.monotonic()-t,cpu_seconds=(u.value+k.value)*1e-7+time.process_time())
write(ROOT/('meter_'+tag+'_'+str(time.time_ns())+'.json'),rec)
print(tag,rc,rec['cpu_seconds'])
sys.exit(rc)
