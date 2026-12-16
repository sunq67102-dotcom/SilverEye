"""Compute raw-content hashes, perceptual fingerprints and embeddings. Offline."""
from v3_pool import *
import time,concurrent.futures as cf
def image(path):
    b=Path(path).read_bytes()
    im=cv2.imdecode(np.frombuffer(b,np.uint8),1)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    low=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8]
    g=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    fingerprint=np.vstack([np.packbits(low>np.median(low)),np.packbits(g[:,1:]>g[:,:-1])])
    return hashed(b),fingerprint,gray.size,cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1]
def vision(keys):
    import torch,timm
    from timm.models.vision_transformer import checkpoint_filter_fn
    from safetensors.torch import load_file
    model=timm.create_model('vit_small_patch14_dinov2.lvd142m',img_size=224,num_classes=0,pretrained=False)
    model.load_state_dict(checkpoint_filter_fn(load_file(str(RAW/'dinov2_small.safetensors')),model))
    model.cuda().half().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda');std=torch.tensor([.229,.224,.225],device='cuda')
    with torch.inference_mode(),cf.ThreadPoolExecutor(4) as pool:
        for key in keys:
            data=pd.read_parquet(CACHE/(key+'.parquet'))
            h=[];ph=[];size=[];feat=[]
            for i in range(0,len(data),64):
                a,b,c,rgb=zip(*pool.map(image,data.file_path.iloc[i:i+64]))
                h.extend(a);ph.extend(b);size.extend(c)
                x=((torch.from_numpy(np.stack(rgb)).cuda()/255-mean)/std).half().permute(0,3,1,2)
                y=model(x).float()
                feat.append(torch.nn.functional.normalize(y).cpu().numpy())
                if i%3200==0:print(key,i,flush=True)
            np.savez(CACHE/(key+'.npz'),id=np.array(data.sample_id.tolist()),sha=h,fp=ph,size=size,emb=np.vstack(feat))
def sound(key,part,n):
    import sherpa_onnx as s
    ext=s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(model=str(RAW/'3dspeaker.onnx'),num_threads=1))
    data=pd.read_parquet(CACHE/(key+'.parquet')).iloc[part::n]
    h=[];fp=[];emb=[];dur=[]
    for i,path in enumerate(data.file_path):
        b=Path(path).read_bytes()
        y,sr=sf.read(io.BytesIO(b),dtype='float32')
        assert sr==16000 and y.ndim==1 and np.isfinite(y).all() and np.max(abs(y))>0,path
        h.append(hashed(b));dur.append(len(y))
        # Frequency-warped log-band envelopes, normalized over time.
        spec=abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y,400)[::320]*np.hanning(400),n=512))
        bands=np.array([0,3,6,10,15,21,30,44,65,96,140,195,257])
        z=np.log(1e-5+np.add.reduceat(spec,bands[:-1],axis=1))
        z=cv2.resize(z,(12,32),interpolation=cv2.INTER_AREA)
        z-=z.mean(0)
        fp.append((z/(np.linalg.norm(z)+1e-8)).flatten().astype('float32'))
        st=ext.create_stream()
        start=max(0,len(y)//2-14400)
        st.accept_waveform(sr,y[start:start+28800]);st.input_finished()
        emb.append(ext.compute(st))
        if i%1000==0:print(key,part,i,flush=True)
    np.savez(CACHE/f'{key}_{part}_{n}.npz',id=np.array(data.sample_id.tolist()),sha=h,fp=fp,size=dur,emb=np.array(emb,dtype='float32'))
if __name__=='__main__':
    if sys.argv[1]=='vision':vision(sys.argv[2:])
    else:sound(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
