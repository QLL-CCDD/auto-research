"""Local report archive and bounded retrieval. No network, no scheduler, no deletion."""
import argparse, hashlib, json, os, re, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone

from controller_paths import find_repo_root, runtime_root

M=runtime_root(Path(__file__).resolve().parent)
D=M.parent
H=find_repo_root(Path(__file__).resolve().parent)/'docs/handoff/a2r_solvers'
STORE=M/'report_archive'
PAGES=['status.md','findings.md','experiments.md','evidence.md','records/README.md']
LANES=('CPL','DIS','PRE','DAM','BUD')
REPORT=re.compile(r'(CPL|DIS|PRE|DAM|BUD)-v(\d+)(_[A-Za-z0-9]+)?\.md')
def sha(v): return hashlib.sha256(v).hexdigest()
def fail(t): raise SystemExit(t)
def sig(p):
    st=p.stat()
    return [st.st_size,st.st_mtime_ns]
def logs():
    for f in sorted(STORE.glob('*.json')):
        x=json.loads(f.read_text('utf8'))
        if f.stem!=x['id'] or not f.with_suffix('.zip').is_file(): fail('check archive '+f.name)
        yield x
def saved():
    d={}
    for log in logs():
        for name,item in log['reports'].items():d[name]=(log['id'],item)
    return d
def pairs():
    for p in (H/'records').glob('*-v*.md'):
        m=REPORT.fullmatch(p.name)
        if m: yield m[1],int(m[2]),p,p.with_stem(p.stem+'-review')
def state(p,q,old):
    if not q.is_file() or q.stat().st_mtime_ns<p.stat().st_mtime_ns:return 'unpaired'
    if p.name not in old:return 'current'
    batch,v=old[p.name]
    return batch if [sig(p),sig(q)]==v['stats'] else 'changed'
def verify(zp,meta):
    if sha(zp.read_bytes())!=meta['sha256']:fail('archive hash '+zp.name)
    with zipfile.ZipFile(zp) as z:
        if len(z.namelist())!=len(meta['files']) or set(z.namelist())!=set(meta['files']):fail('members')
        for f,digest in meta['files'].items():
            if sha(z.read(f))!=digest:fail('member hash '+f)
def seal(id_,ranges):
    if not re.fullmatch('[0-9]{8}-[a-z0-9-]+',id_):fail('batch format YYYYMMDD-name')
    STORE.mkdir(exist_ok=True)
    dest=STORE/(id_+'.zip')
    if dest.exists() or dest.with_suffix('.json').exists():fail('existing batch')
    old=saved(); picks={}; data={f:(H/f).read_bytes() for f in PAGES}
    for s in ranges:
        match=re.fullmatch(r'(CPL|DIS|PRE|DAM|BUD):(\d+)-(\d+)',s)
        if not match:fail('expected LANE:start-end')
        k=match[1];lo,hi=map(int,match.groups()[1:])
        root=D/('A2R-'+k)
        latest=max(int(d.name[1:]) for d in root.glob('v*') if d.name[1:].isdigit() and d.is_dir())
        if lo>hi or hi>=latest:fail('range overlaps current version')
        for n in range(lo,hi+1):
            p=H/'records'/f'{k}-v{n}.md';q=p.with_stem(p.stem+'-review')
            d=root/f'v{n}'
            if not (d/'brief.md').is_file() or not p.is_file() or p.name in picks or state(p,q,old)!='current':fail('not closed and paired '+p.name)
            row={'stats':[sig(p),sig(q)]}
            for f in [p,q]:
                if f.is_symlink():fail('symlink')
                raw=f.read_bytes();data['records/'+f.name]=raw
                if f==p: row['title']=raw.decode('utf-8-sig').splitlines()[0].strip('# ')[:120]
            picks[p.name]=row
    if not picks:fail('no selected pairs')
    meta={'id':id_,'utc':datetime.now(timezone.utc).isoformat(),'ranges':ranges,'files':{n:sha(v) for n,v in data.items()},'reports':picks}
    with tempfile.TemporaryDirectory(dir=STORE) as td:
        tmp=Path(td)/dest.name
        with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f,raw in data.items():z.writestr(f,raw)
        meta['sha256']=sha(tmp.read_bytes());verify(tmp,meta)
        for f,digest in meta['files'].items():
            if sha((H/f).read_bytes())!=digest:fail('changed during seal '+f)
        jf=tmp.with_suffix('.json');jf.write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':')),encoding='utf8')
        tmp.rename(dest);jf.rename(dest.with_suffix('.json'))
    print(id_,len(picks),'pairs',len(data),'files',meta['sha256'])
def main():
    a=argparse.ArgumentParser(description=__doc__)
    sub=a.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('seal',help='Explicitly selected, finished and reviewed ranges only');s.add_argument('batch');s.add_argument('ranges',nargs='+')
    sub.add_parser('verify')
    s=sub.add_parser('list');s.add_argument('--lane',choices=LANES);s.add_argument('--find');s.add_argument('--limit',type=int,default=5)
    s=sub.add_parser('read');s.add_argument('batch');s.add_argument('member');s.add_argument('--offset',type=int,default=0);s.add_argument('--chars',type=int,default=1200)
    args=a.parse_args()
    if args.cmd=='seal':return seal(args.batch,args.ranges)
    if args.cmd=='verify':
        for m in logs():
            verify(STORE/(m['id']+'.zip'),m)
            diff=[f for f,v in m['files'].items() if f not in PAGES and (not (H/f).is_file() or sha((H/f).read_bytes())!=v)]
            print(m['id'],len(m['files']),'archive OK; original path differences',len(diff),diff[:6])
            if diff:fail('check changed evidence')
        return
    if args.cmd=='read':
        m=next((x for x in logs() if x['id']==args.batch),None)
        if not m or args.member not in m['files']:fail('member not indexed')
        with zipfile.ZipFile(STORE/(m['id']+'.zip')) as z:raw=z.read(args.member)
        if sha(raw)!=m['files'][args.member]:fail('bad member')
        j=max(0,args.offset);print(raw.decode('utf-8-sig')[j:j+max(1,min(args.chars,4000))]);return
    old=saved(); rows=list(pairs())
    for lane in ([args.lane] if args.lane else LANES):
        visible=[];cold=0
        for k,n,p,q in sorted(rows,key=lambda v:-v[1]):
            if k!=lane:continue
            flag=state(p,q,old)
            if flag not in ('current','changed','unpaired'):
                cold+=1
                if not args.find:continue
                title=old[p.name][1]['title']
            else:
                with p.open(encoding='utf-8-sig') as fp:title=fp.readline().strip('# \r\n')[:120]
            if args.find and args.find.casefold() not in (p.stem+' '+title).casefold():continue
            visible.append((p.stem,flag,title))
        print(lane,'archived',cold,'matches' if args.find else 'outside archive',len(visible))
        for item in visible[:max(1,min(args.limit,20))]:print(*item)
if __name__=='__main__':main()

