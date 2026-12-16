"""Resolve local, research-only candidates. Paths in manifests are project relative."""
from pathlib import Path
import sys,os,hashlib,io,json,re,tarfile
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'.cache/v3pkgs'))
for key,sub in {'TMP':'tmp','TEMP':'tmp','HF_HOME':'huggingface','TORCH_HOME':'torch','MODELSCOPE_CACHE':'modelscope','NUMBA_CACHE_DIR':'numba','XDG_CACHE_HOME':'xdg'}.items():
    os.environ[key]=str(ROOT/'.cache'/sub)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import cv2,numpy as np,pandas as pd,pyarrow.parquet as pq,soundfile as sf
from scipy import signal
from PIL import Image
cv2.setNumThreads(1)
RAW=Path('01_raw_v3')
CLEAN=Path('02_cleaned_v3')
CACHE=Path('.cache/v3prep')
OUT=Path('03_splits_v3')
for d in (RAW,CLEAN,CACHE,OUT):d.mkdir(exist_ok=True)
def hashed(b):return hashlib.sha256(b).hexdigest()
def code(s):return hashed(s.encode())[:24] if s else ''
def row(uid,ds,src,path,group,kind,label,txt='',old=''):
    path=Path(path)
    if path.is_absolute():path=path.relative_to(ROOT)
    return dict(sample_id=uid,dataset=ds,source=src,file_path=path.as_posix(),group_id=group,family=kind,label=label,text_hash=code(txt),old_split=old)
def writeaudio(dest,y,sr):
    if sr!=16000:y=signal.resample_poly(y,16000,sr)
    if len(y)<12800 or np.max(abs(y))<0.002:return False
    dest.parent.mkdir(parents=True,exist_ok=True)
    buf=io.BytesIO()
    sf.write(buf,np.clip(y,-1,1),16000,format='FLAC')
    dest.write_bytes(buf.getvalue())
    return True
def transcript():
    return {a[0]:''.join(a[1:]) for a in (l.split() for l in (RAW/'AISHELL-1/aishell_transcript_v0.8.txt').read_text(encoding='utf8').splitlines()) if len(a)>1}
def audio():
    texts=transcript()
    for f in sorted((RAW/'AISHELL-1').glob('*.tar.gz')):
        sp=f.name[:5]
        with tarfile.open(f) as tar:
            for rec in tar:
                if not rec.isfile() or not rec.name.endswith('.wav'):continue
                key=Path(rec.name).stem
                if not key.startswith('BAC009'+sp+'W') or key not in texts:continue
                dest=CLEAN/'aishell'/f'{key}.flac'
                if not dest.exists() and not writeaudio(dest,*sf.read(io.BytesIO(tar.extractfile(rec).read()),dtype='float32')):continue
                yield row(key,'D08' if int(sp[1:])>=60 else 'D04','AISHELL-1',dest,'BAC009'+sp,'human',0,texts[key])
    for folder,family in [('sapi_heldout','sapi'),('espeak_heldout','espeak')]:
        for f in sorted((RAW/folder).glob('*')):
            if f.suffix not in ('.wav','.flac'):continue
            key=f.stem.split('_')[0];dest=CLEAN/folder/(key+'.flac')
            if not dest.exists() and not writeaudio(dest,*sf.read(f,dtype='float32')):continue
            yield row(family+key,'D08',family,dest,family,family,1,texts[key])
    base=pd.read_parquet('checkpoints/v3_baseline/audio_splits.parquet')
    paths={}
    for f in Path('01_raw/audio/cfad').glob('*.parquet'):
        paths[f.stem]=pq.read_table(f,columns=['path']).column('path').to_pylist()
    for r in base.itertuples():
        if r.vocoder in ('world','tacohifigan') or r.source=='AISHELL-1':continue
        g=r.speaker_id.removeprefix('cfad_');text=''
        if r.source=='CFAD-selfrecording':g='CFAD_selfrecording_unresolved'
        if r.source=='CFAD-magicread':g='CFAD_read_'+g
        if r.vocoder=='partiallyfake':
            pf,idx=r.sample_id[5:].rsplit('_',1)
            name=Path(paths[pf][int(idx)]).stem
            text=texts.get(name.split('_')[0],'')
        yield row(r.sample_id,'D05' if r.label else 'D04',r.source,r.file_path,g,r.vocoder if r.label else 'human',r.label,text,r.split)
    # Extra clean examples with original corpus indices, not random copies.
    prior=set(base.sample_id)
    for num in [1,3,5,9]:
        f=next(Path('01_raw/audio/cfad').glob(f'test-{num:05d}*'))
        count=0
        for i,record in enumerate(pq.ParquetFile(f).iter_batches(batch_size=100)):
            for j,r in enumerate(record.to_pylist()):
                uid=f'cfad_{f.stem}_{100*i+j:05d}'
                if uid in prior or '/fake_clean/' not in r['path']:continue
                sp=Path(r['path']).stem[:7]
                if not sp.startswith('SSB'):continue
                dest=CLEAN/'cfad'/f'{uid}.flac'
                if not dest.exists() and not writeaudio(dest,*sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32')):continue
                yield row(uid,'D05','CFAD',dest,sp,r['path'].split('/')[-2].lower(),1)
                count+=1
                if count>=350:break
            if count>=350:break
def neural():
    texts=transcript()
    for f in sorted((RAW/'vits_train').glob('*.flac')):
        key,sid=f.stem.split('_')
        yield row('vits'+key,'D05','VITS-fanchen-C',f,'vits_'+sid,'vits',1,texts[key])
def kokoro():
    """将 Kokoro v1.1-zh 留出多音色神经 TTS 统一重采样为 16kHz 单声道 FLAC 并登记入 D08。"""
    texts=transcript()
    for f in sorted((RAW/'kokoro_heldout').glob('*.flac')):
        key,sid=f.stem.split('_')
        dest=CLEAN/'kokoro_heldout'/(key+'_'+sid+'.flac')
        if not dest.exists() and not writeaudio(dest,*sf.read(f,dtype='float32')):continue
        yield row('kokoro'+key,'D08','kokoro',dest,'kokoro_'+sid,'kokoro',1,texts[key])
def save(rows,name):
    df=pd.DataFrame(rows)
    assert df.sample_id.is_unique
    df.to_parquet(CACHE/(name+'.parquet'),index=False)
    print(name,df.groupby(['dataset','source']).size(),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:save(globals()[k](),k)
