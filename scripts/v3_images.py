"""Recover source labels from local snapshots; normalize frame sizes only on new copies."""
from v3_pool import *
def convert(b,uid,folder):
    dest=CLEAN/folder/(uid+'.jpg')
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2])<64:return
        if max(im.shape[:2])>512:
            r=512/max(im.shape[:2]);im=cv2.resize(im,None,fx=r,fy=r,interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(dest),im,[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(str(dest))
    return dest
def originals():
    for r in pd.read_parquet('checkpoints/v3_baseline/vision_splits.parquet').itertuples():
        if not r.source.startswith('OpenFake'):continue
        ds='D07' if 'Reddit' in r.source else ('D02' if r.label else 'D01')
        yield row(r.sample_id,ds,r.source,r.file_path,r.group_id,r.generator,r.label,old=r.split)
    for f in sorted((CLEAN/'eco_val').glob('media_*.jpg')):
        l=-1 if '96352b94' in f.name else int(any(x in f.name for x in ('db5e9e6b','f69f4283')))
        yield row(f.stem,'D07','phone_regression',f,f.stem,'case_label',l)
    for f in (RAW/'lfw').glob('*.parquet'):
        for batch in pq.ParquetFile(f).iter_batches(128):
            for x in batch.to_pylist():
                uid='lfw_'+code(x['filename'])
                ident=code(x['filename'].rsplit('_',1)[0])
                dest=convert(x['image']['bytes'],uid,'lfw')
                if dest:yield row(uid,'D01','LFW',dest,'lfw_'+ident,'real',0)
def cdf():
    seen=set()
    for f in sorted(Path('.cache/huggingface/hub/blobs').glob('*/*')):
        if f.stat().st_size<10000000 or not Path(str(f)+'.refs').exists():continue
        if 'with_id_celeb-df-image-dataset' not in Path(str(f)+'.refs').read_text():continue
        for i,batch in enumerate(pq.ParquetFile(f).iter_batches(100)):
            for j,x in enumerate(batch.to_pylist()):
                s=x['original_file_name']
                if x['label']!='Fake' or 'id' not in s or s in seen:continue
                seen.add(s)
                uid='cdf3_'+f.name[:10]+'_'+str(i*100+j)
                dest=convert(x['image']['bytes'],uid,'cdf3')
                if dest:
                    fam='face_swap_lipsync' if 'faceswap' in s else ('lip_drive' if 'wavtolip' in s else 'face_manipulated')
                    z=row(uid,'D02','with_id_celeb-df',dest,'cdf_'+s.split('_')[0],fam,1)
                    z['video_id']=s;yield z
def sfhq():
    import zipfile
    for f in sorted((RAW/'SFHQ_256').glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                if not name.endswith('.jpg'):continue
                uid=Path(name).stem
                dest=convert(z.read(name),uid,'sfhq')
                if dest:yield row(uid,'D02','SFHQ',dest,uid,'synthetic_portrait',1)
def faces():
    for f in sorted((RAW/'140k-Real-and-Fake-Faces').glob('*.parquet')):
        for i,b in enumerate(pq.ParquetFile(f).iter_batches(100)):
            for j,x in enumerate(b.to_pylist()):
                if i*100+j>=8000:return
                assert x['label']==x['generator']
                uid='faces140_'+str(i*100+j)
                dest=convert(x['image']['bytes'],uid,'faces140')
                if not dest:continue
                if x['label']:yield row(uid,'D02','StyleGAN',dest,uid,'stylegan',1)
                else:yield row(uid,'D01','FFHQ',dest,uid,'real',0)
def dfd():
    """从 FaceForensics-DFD 提取 3 组 100% 演员零重叠的独立换脸视频帧（每视频限抽 2–4 帧）。"""
    set_a={'02','06','09','12','13','15','18','26','27'}
    set_b={'01','03','04','07','11','14','20','21','25'}
    set_c={'05','08','16','17','28'}
    pf=pq.ParquetFile(RAW/'FaceForensics-DFD/dfd_train_0.parquet')
    per_vid={}
    for bi,b in enumerate(pf.iter_batches(batch_size=500)):
        for j,x in enumerate(b.to_pylist()):
            p=x['image']['path']
            m=re.match(r'^(\d+)_(\d+)__(.+?)_frame(\d+)\.jpg$',p)
            if not m:continue
            a1,a2,vid,fr=m.groups()
            if a1 in set_a and a2 in set_a: grp,limit='dfd_setA',2
            elif a1 in set_b and a2 in set_b: grp,limit='dfd_setB',2
            elif a1 in set_c and a2 in set_c: grp,limit='dfd_setC',4
            else: continue
            vkey=f'dfd_{a1}_{a2}__{vid}'
            per_vid.setdefault(vkey,(grp,limit,[]))[2].append((int(fr),x['image']['bytes']))
    for vkey,(grp,limit,frames) in sorted(per_vid.items()):
        frames.sort(key=lambda t:t[0])
        if len(frames)<=limit: chosen=frames
        else:
            idxs=np.linspace(0,len(frames)-1,limit,dtype=int)
            chosen=[frames[i] for i in sorted(set(idxs.tolist()))]
        for fr,bts in chosen:
            uid=f'{vkey}_f{fr:04d}'
            dest=convert(bts,uid,'dfd')
            if dest:
                z=row(uid,'D02','FaceForensics-DFD',dest,grp,'face_swap_dfd',1)
                z['video_id']=vkey
                yield z
def tiny():
    names=['real','ADM','BigGAN','GLIDE','Midjourney','SD14','SD15','VQDM','Wukong']
    for f in sorted((RAW/'Tiny-GenImage').glob('*.parquet')):
        for i,b in enumerate(pq.ParquetFile(f).iter_batches(64)):
            for j,x in enumerate(b.to_pylist()):
                uid='tiny_'+f.name[6:11]+'_'+str(i*64+j)
                dest=convert(x['image']['bytes'],uid,'tiny')
                if dest:yield row(uid,'D08','Tiny-GenImage',dest,uid,names[x['generator']],x['label'])
if __name__=='__main__':
    for k in sys.argv[1:]:save(globals()[k](),k)
