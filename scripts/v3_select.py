"""Build source-disjoint manifests. Do not use the regression or blind sets for model selection."""
from v3_pool import *
import faiss
faiss.omp_set_num_threads(4)
class Groups:
    def __init__(self,n):self.p=list(range(n))
    def root(self,i):
        while self.p[i]!=i:
            self.p[i]=self.p[self.p[i]];i=self.p[i]
        return i
    def union(self,a,b):
        a,b=self.root(a),self.root(b)
        if a!=b:self.p[max(a,b)]=min(a,b)
    def ids(self):return [self.root(i) for i in range(len(self.p))]
def edges(x,threshold,binary=False):
    x=np.ascontiguousarray(x)
    if binary:index=faiss.IndexBinaryFlat(64)
    else:
        assert np.isfinite(x).all()
        faiss.normalize_L2(x)
        index=faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    limits,scores,ids=index.range_search(x,threshold)
    i=np.repeat(np.arange(len(x)),np.diff(limits).astype(int));ok=ids>i
    return i[ok],ids[ok],scores[ok]
def combine(keys):
    frames=[]; features=[]
    for key,n in keys:
        frame=pd.read_parquet(CACHE/(key+'.parquet'))
        for i in range(n or 1):
            path=CACHE/(f'{key}_{i}_{n}.npz' if n else key+'.npz')
            d=np.load(path)
            sub=frame.iloc[i::n or 1]
            assert np.array_equal(sub.sample_id,d['id'])
            frames.append(sub)
            features.append({k:d[k] for k in ('sha','size','fp','emb')})
    df=pd.concat(frames,ignore_index=True).fillna('')
    feat={k:np.concatenate([a[k] for a in features]) for k in features[0]}
    df['sha256']=feat['sha'];df['extent']=feat['size']
    return df,feat
def cluster(mode):
    vision=mode=='vision'
    d,f=combine([('originals',0),('cdf',0),('dfd',0),('tiny',0),('sfhq',0),('faces',0)] if vision else [('audio',5),('neural',1),('kokoro',1)])
    m=len(d);dup=Groups(m);similar=Groups(m)
    seen={}
    for i,h in enumerate(d.sha256):
        dup.union(i,seen.setdefault(h,i))
    stats={'candidates':m,'exact_removed':m-len(seen)}
    if vision:
        for j in range(2):
            a,b,_=edges(f['fp'][:,j],7,True)
            for x,y in zip(a,b):dup.union(x,y)
        a,b,s=edges(f['emb'],.94)
        for x,y,v in zip(a,b,s):
            similar.union(x,y)
            if v>.997:dup.union(x,y)
    else:
        a,b,s=edges(f['fp'],.88)
        emb=f['emb'];faiss.normalize_L2(emb)
        for x,y,v in zip(a,b,s):
            spk=emb[x]@emb[y]
            if v>.992 or (spk>.94 and v>.96):dup.union(x,y)
            if v>.98 or spk>.85:similar.union(x,y)
    stats['near_removed']=len(seen)-len(set(dup.ids()))
    d['dup']=dup.ids()
    for i,j in enumerate(dup.ids()):similar.union(i,j)
    d['cluster_id']=[mode+'_'+str(x) for x in similar.ids()]
    d['priority']=d.dataset.map({'D07':2,'D08':1}).fillna(0)
    d.loc[d.source=='phone_regression','priority']=3
    d=d.sort_values(['priority','extent'],ascending=False,kind='stable').drop_duplicates('dup')
    if vision:
        d=d[~((d.dataset=='D08')&d.family.isin(['SD14','SD15','Midjourney']))]
        d=d[~((d.dataset=='D02')&d.family.str.contains('flux|wan-video|kling',case=False))]
    else:
        # Local edits do not carry an unambiguous whole-clip source label.
        d=d[d.family!='partiallyfake']
    d=d.sort_values('priority',ascending=False,kind='stable')
    d=d[~d.text_hash.duplicated() | (d.text_hash=='')]
    high=d.groupby('cluster_id').priority.transform('max')
    d=d[(high==0)|(d.priority==high)|((d.priority==2)&(high==3))].copy()
    d=d.reset_index(drop=True)
    linked=Groups(len(d))
    for col in ['group_id','cluster_id','text_hash']:
        seen={}
        for i,h in enumerate(d[col]):
            if h:linked.union(i,seen.setdefault(h,i))
    if vision:
        seen={}
        for i,s in enumerate(d.video_id):
            for name in re.findall('id[0-9]+',s):
                linked.union(i,seen.setdefault(name,i))
    d['block']=[mode+'_'+str(i) for i in linked.ids()]
    print(stats,flush=True)
    print(d.groupby(['dataset','source']).size().to_string(),flush=True)
    d.to_parquet(CACHE/(mode+'_grouped.parquet'),index=False)
    (CACHE/(mode+'_stats.json')).write_text(json.dumps(stats))
def allocate(mode):
    d=pd.read_parquet(CACHE/(mode+'_grouped.parquet'))
    d=d.sample(frac=1,random_state=713)
    old_tr_blocks=set(d.loc[d.old_split=='train','block']) if 'old_split' in d.columns else set()
    main=d[d.priority==0].copy()
    reg=d[d.dataset=='D07'].sort_values('priority',ascending=False,kind='stable').head(1000).copy()
    reg['split']='regression'
    d08_all=d[d.dataset=='D08']
    d08_counts=d08_all.groupby('label').size()
    if len(d08_counts) != 2:
        raise ValueError('Blind set must contain both classes')
    blind_per_class=min(1250,int(d08_counts.min()))
    if mode=='audio':
        # 音频 D08 Fake 按家族（sapi / espeak / kokoro）轮询均衡抽样，避免单一家族挤占全部名额
        real_b=d08_all[d08_all.label==0].head(blind_per_class)
        fake_all=d08_all[d08_all.label==1]
        fams=sorted(fake_all.family.unique().tolist())
        buckets=[fake_all[fake_all.family==fm].index.tolist() for fm in fams]
        picked_idx=[]; ptr=[0]*len(buckets)
        while len(picked_idx)<blind_per_class:
            progressed=False
            for bi,b in enumerate(buckets):
                if ptr[bi]<len(b) and len(picked_idx)<blind_per_class:
                    picked_idx.append(b[ptr[bi]]); ptr[bi]+=1; progressed=True
            if not progressed:break
        fake_b=fake_all.loc[picked_idx]
        blind=pd.concat([real_b,fake_b],ignore_index=True).copy()
    else:
        blind=d08_all.groupby('label').head(blind_per_class).copy()
    blind['split']='blind_test'
    assert not (set(main.block)&set(blind.block)),'main/blind block overlap'
    assert not (set(main.block)&set(reg.block)),'main/reg block overlap'
    assert not (set(reg.block)&set(blind.block)),'D07/D08 block overlap'
    assert not (set(blind.block)&old_tr_blocks),'old_train leaked into blind_test'
    if mode=='vision':
        # Limit repeated LFW portraits before selecting the final 10k.
        main=main[(main.source!='LFW')|(main.groupby('group_id').cumcount()<12)]
    bins=pd.crosstab(main.block,main.label)
    print('groups',len(bins),bins.sum().tolist(),bins.max().tolist(),'old_tr_blocks',len(old_tr_blocks),flush=True)
    # Never split a connected component. Keep old_split=='train' blocks strictly on the train side.
    assignments={}
    rng=np.random.default_rng(731)
    size=750 if mode=='vision' else 1000
    vits_per_block=main[main.source=='VITS-fanchen-C'].groupby('block').size().to_dict() if mode=='audio' else {}
    vits_cap=180 if mode=='audio' else 10**9
    vits_used={'calib':0,'val':0}
    needs={'calib':np.array([size,size]),'val':np.array([size,size])}

    elig=bins.loc[~bins.index.isin(old_tr_blocks)]
    elig_ids=list(elig.index)
    elig_vals=elig.to_numpy()
    perm=rng.permutation(len(elig_ids))

    # 视觉模式优先把独立演员子图 FaceForensics-DFD（dfd_setA -> val, dfd_setB -> calib）定点放入验证与校准，
    # 而 dfd_setC 与 CelebDF 保留在 train 侧，实现三集零人物重叠的换脸全覆盖！
    if mode=='vision':
        for grp_name,target_split in (('dfd_setA','val'),('dfd_setB','calib')):
            grp_blocks=main.loc[main.group_id==grp_name,'block'].unique().tolist()
            for bid in grp_blocks:
                if bid in elig.index and bid not in assignments:
                    assignments[bid]=target_split
                    needs[target_split]=needs[target_split]-bins.loc[bid].to_numpy()
        # dfd_setC 显式保留给 train，不参与 val/calib 抽选
        dfd_train_blocks=set(main.loc[main.group_id=='dfd_setC','block'].unique().tolist())
    else:
        dfd_train_blocks=set()

    # Pass 1: interleave normal-sized blocks across calib/val with VITS cap so train keeps majority of neural TTS
    turn=0
    for idx in perm:
        bid=elig_ids[idx]
        if bid in assignments or bid in dfd_train_blocks:continue
        a=elig_vals[idx]
        if np.all(needs['calib']<=0) and np.all(needs['val']<=0):break
        for off in (0,1):
            name=('calib','val')[(turn+off)%2]
            need=needs[name]
            if np.all(need<=0):continue
            vb=vits_per_block.get(bid,0)
            if vb>0 and vits_used[name]+vb>vits_cap:continue
            if np.any(a>np.maximum(0,need)+20) or not ((a>0)&(need>0)).any():continue
            assignments[bid]=name
            needs[name]=need-a
            vits_used[name]+=vb
            turn+=1
            break

    # Pass 2: if any split still has remaining need, assign whole untouched non-old_train blocks with minimal overflow
    # while guaranteeing train retains at least (10000 - size*2) samples per class.
    train_min=np.array([10000-size*2,10000-size*2])
    total_all=bins.to_numpy().sum(axis=0)
    used_all=np.zeros(2,dtype=int)
    for bid in assignments:
        used_all+=bins.loc[bid].to_numpy()
    for name in ('calib','val'):
        while np.any(needs[name]>0):
            need=needs[name]
            best_bid=None; best_key=None
            for bid in elig_ids:
                if bid in assignments or bid in dfd_train_blocks:continue
                a=bins.loc[bid].to_numpy()
                if not ((a>0)&(need>0)).any():continue
                if np.any(total_all-(used_all+a)<train_min):continue
                vb=vits_per_block.get(bid,0)
                if vb>0 and vits_used[name]+vb>vits_cap+60:continue
                cover=int(np.minimum(a,np.maximum(0,need)).sum())
                overflow=int(np.maximum(0,a-np.maximum(0,need)).sum())
                key=(overflow,-cover,bid)
                if best_key is None or key<best_key:
                    best_key=key; best_bid=bid
            if best_bid is None:
                raise ValueError((name,needs[name]))
            a=bins.loc[best_bid].to_numpy()
            assignments[best_bid]=name
            needs[name]=need-a
            used_all+=a
            vits_used[name]+=vits_per_block.get(best_bid,0)

    main['split']=main.block.map(assignments).fillna('train')
    assert not (set(main.loc[main.split.isin(['val','calib']),'block'])&old_tr_blocks),'old_train leaked into val/calib'
    # Use all available neural / independent faceswap examples before filling remaining quota.
    main['rank']=main.source.map({'VITS-fanchen-C':3,'FaceForensics-DFD':3,'OpenFakeTiny':2,'with_id_celeb-df':2,'FFHQ':1,'StyleGAN':1}).fillna(0)
    main=main.sort_values('rank',ascending=False,kind='stable')
    sections=[]
    for s,n in [('train',10000-size*2),('val',size),('calib',size)]:
        x=main[main.split==s].groupby('label').head(n)
        if x.groupby('label').size().tolist()!=[n,n]: raise ValueError((s,x.groupby('label').size()))
        sections.append(x)
    final=pd.concat(sections+[reg,blind],ignore_index=True)
    for col in final.columns:
        if final[col].dtype == object or str(final[col].dtype) in ('string', 'str'):
            final[col]=final[col].fillna('')
    final['modality']=mode
    final['parent_id']=final.sample_id
    final['effect']='source'
    final['strength']='unknown'
    final['parameters']='{}'
    final=final.drop(columns=['rank','priority','dup'])
    alloc_meta={
        'mode':mode,
        'd08_target_per_class':1250,
        'd08_actual_per_class':blind_per_class,
        'd08_shortfall_per_class':1250-blind_per_class,
        'd08_available_by_label':{str(k):int(v) for k,v in d08_counts.to_dict().items()},
        'old_train_blocks_locked_to_train':len(old_tr_blocks),
        'd07_d08_block_overlap':0,
    }
    (CACHE/(mode+'_alloc_meta.json')).write_text(json.dumps(alloc_meta,indent=2,ensure_ascii=False))
    print('alloc_meta',alloc_meta,flush=True)
    print(pd.crosstab(final.dataset,final.split).to_string(),flush=True)
    print(pd.crosstab(final.source,final.split).to_string(),flush=True)
    final.to_parquet(CACHE/(mode+'_pick.parquet'),index=False)
if __name__=='__main__':
    if 'reuse' not in sys.argv:cluster(sys.argv[1])
    allocate(sys.argv[1])
