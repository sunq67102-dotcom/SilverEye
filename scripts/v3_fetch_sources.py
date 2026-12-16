"""Fetch selected public HF shards by pinned commit, check size and LFS hash."""
import hashlib, pathlib, requests, sys, time, json, concurrent.futures as cf
ROOT=pathlib.Path(__file__).resolve().parents[1]/'01_raw_v3'
ROOT.mkdir(exist_ok=True)
def fetch(job):
    repo, name, rev, size, digest = job
    dest=ROOT/repo.split('/')[-1]/pathlib.Path(name).name
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+'.part')
    if dest.exists() and dest.stat().st_size==size:
        return
    for trial in range(4):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset>=size: offset=0
            url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}'
            with requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True, timeout=(12,40)) as r:
                if r.status_code not in (200,206): raise ValueError(r.status_code)
                if r.status_code==206 and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'): raise ValueError('wrong range')
                with tmp.open('ab' if offset and r.status_code==206 else 'wb') as out:
                    for chunk in r.iter_content(262144):out.write(chunk)
            if tmp.stat().st_size!=size:raise ValueError('truncated')
            if digest:
                with tmp.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('wrong SHA')
            tmp.replace(dest)
            print('OK',dest.name,flush=True)
            return
        except Exception as e:print(dest.name,trial,type(e).__name__,str(e)[:80],flush=True);time.sleep(2)
    raise RuntimeError(name)
if __name__=='__main__':
    jobs=[]
    for arg in sys.argv[1:]:
        repo,part,low,high=arg.split(':')
        file=ROOT/(repo.replace('/','_')+'.json')
        if not file.exists():
            resp=requests.get('https://huggingface.co/api/datasets/'+repo+'?blobs=true',timeout=25);resp.raise_for_status()
            file.write_text(json.dumps(resp.json()))
        d=json.loads(file.read_text())
        fs=[f for f in d['siblings'] if f['rfilename'].startswith(part)]
        if not fs:raise ValueError(arg)
        for f in fs[int(low):int(high)]:
            jobs.append((repo,f['rfilename'],d['sha'],f['size'],f.get('lfs',{}).get('sha256')))
    with cf.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,jobs))
