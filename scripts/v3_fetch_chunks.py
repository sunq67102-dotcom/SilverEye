"""Resume large shards via HTTP ranges; accept only pinned, SHA-verified files."""
import concurrent.futures as cf, hashlib,json,sys,pathlib,requests,time,shutil
from v3_fetch_sources import ROOT
tasks=[]
files=[]
def download(task):
    url,start,end,p=task
    if p.exists() and p.stat().st_size==end-start+1:return
    for n in range(5):
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(12,40)) as r:
                if r.status_code!=206 or not r.headers['Content-Range'].startswith(f'bytes {start}-{end}/') or len(r.content)!=end-start+1:raise ValueError(r.status_code)
                p.write_bytes(r.content)
                return
        except Exception as e:
            if n==4:print('failed',p,e.__class__.__name__,flush=True);return
            time.sleep(2+n)
for arg in sys.argv[1:]:
    repo,part,lo,hi=arg.split(':')
    meta=json.loads((ROOT/(repo.replace('/','_')+'.json')).read_text())
    for f in [f for f in meta['siblings'] if f['rfilename'].startswith(part)][int(lo):int(hi)]:
        name=f['rfilename']
        dest=ROOT/repo.split('/')[-1]/pathlib.Path(name).name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():continue
        size=f['size']
        url=f'https://huggingface.co/datasets/{repo}/resolve/main/{name}'
        tmp=dest.with_suffix(dest.suffix+'.part')
        pieces=[tmp] if tmp.exists() and tmp.stat().st_size<size else []
        step=8*1024**2
        for start in range(tmp.stat().st_size if pieces else 0,size,step):
            p=dest.with_suffix('.chunk'+str(start))
            pieces.append(p);tasks.append((url,start,min(start+step,size)-1,p))
        files.append((dest,pieces,f['lfs']['sha256']))
def assemble(entry):
    dest,pieces,sha=entry
    if not all(p.exists() for p in pieces):return False
    out=dest.with_suffix('.joining')
    with out.open('wb') as g:
        for p in pieces:
            with p.open('rb') as r:shutil.copyfileobj(r,g)
    with out.open('rb') as g:assert hashlib.file_digest(g,'sha256').hexdigest()==sha
    out.replace(dest);print('verified',dest,flush=True)
    return True
with cf.ThreadPoolExecutor(12) as pool:
    done=set()
    for k,_ in enumerate(cf.as_completed([pool.submit(download,t) for t in tasks])):
        _.result()
        if k%10==0:print(k,len(tasks),flush=True)
        for i,entry in enumerate(files):
            if i not in done and assemble(entry):done.add(i)
    if len(done)!=len(files):raise SystemExit(1)
