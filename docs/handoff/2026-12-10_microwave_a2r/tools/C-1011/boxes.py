import re,sys
t=open(sys.argv[1]).read()
body=None
for m in re.finditer(r'(?:over "(Body|Door|Turntable|Release_button)")|(?:def Cube "(\w+)".*?\{(.*?)\n\s*\})',t,re.S):
    if m[1]: body=m[1]; continue
    b=m[3]
    f=lambda k:[float(v) for v in re.search(k+r' = \((.*?)\)',b)[1].split(',')]
    c=f('xformOp:translate'); s=f('xformOp:scale')
    print(f"{body:8s} {m[2]:16s}", " ".join(f"{'xyz'[i]}[{c[i]-s[i]/2:+.4f},{c[i]+s[i]/2:+.4f}]" for i in range(3)))
