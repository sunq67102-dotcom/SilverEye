"""Produce 1,000 controlled examples per effect, split-inheriting, symmetric by source label."""
from v3_pool import *
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(ROOT/'.cache/v3audio'))
import pedalboard
V=['skin_smoothing_light','skin_smoothing_medium','skin_smoothing_heavy','face_warp',
   'filter','sticker','background_blur','sharpen','caption_compression','visual_mix']
A=['pitch_up','pitch_down','timbre_eq','denoise_light','denoise_heavy','reverb',
   'tempo','speech_enhance','music','audio_mix']
music=sorted(Path('02_cleaned/bgm_noise').rglob('*.flac'))
def vision(im,tag,r):
    h,w=im.shape[:2];params={};mix=tag=='visual_mix'
    if tag.startswith('skin') or tag=='face_warp' or tag=='background_blur' or mix:
        y,x=np.mgrid[:h,:w].astype('float32')
        dx=(x-w*.5)/w;dy=(y-h*.5)/h
        mask=np.clip((1.15-((dx/.33)**2+(dy/.42)**2))*3,0,1)[:,:,None]
    if tag.startswith('skin') or mix:
        level=1 if mix else V.index(tag)
        strength=[.32,.62,.9][level]
        sigma=[24,46,78][level]
        # 结合中心椭圆与柔和 YCrCb 肤色软掩码，使磨皮更贴合人脸皮肤区域，同时诚实记录模拟区域参数
        ycrcb=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb)
        skin=((ycrcb[:,:,1]>=130)&(ycrcb[:,:,1]<=178)&(ycrcb[:,:,2]>=75)&(ycrcb[:,:,2]<=132)).astype('float32')
        skin_soft=cv2.GaussianBlur(skin,(15,15),0)[:,:,None]
        skin_cov=float((skin_soft*mask).mean())
        eff_mask=mask*(0.30+0.70*skin_soft) if skin_cov>=0.04 else mask
        sm=cv2.bilateralFilter(im,[5,9,13][level],sigma,6)
        im=np.rint(im+(sm.astype('float32')-im)*eff_mask*strength).astype('uint8')
        params.update(region='center_ellipse_skin_proxy' if skin_cov>=0.04 else 'center_ellipse_proxy',skin_coverage=round(skin_cov,4),alpha=strength,sigma_color=sigma)
    if tag=='face_warp':
        amount=r.uniform(.08,.18)
        im=cv2.remap(im,x+dx*w*amount*mask[:,:,0],y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        params.update(horizontal_warp=amount,region='center_ellipse_proxy')
    if tag=='filter' or mix:
        gain=r.choice([[.82,1.,1.12],[1.14,1.,.86],[.94,1.1,1.04]]).tolist()
        im=np.clip(im*np.array(gain),0,255).astype('uint8')
        params['bgr_gain']=gain
    if tag=='sticker':
        x0,y0=int(w*.73),int(h*.22);a=max(5,int(w*.092))
        overlay=im.copy()
        cv2.circle(overlay,(x0,y0),a,(50,210,255),-1,cv2.LINE_AA)
        for side in (-1,1):cv2.circle(overlay,(x0+side*a//3,y0-a//4),max(1,a//8),(24,45,70),-1)
        cv2.ellipse(overlay,(x0,y0),(a//2,a//2),0,20,160,(24,45,70),max(1,a//10))
        im=cv2.addWeighted(im,.12,overlay,.88,0);params['type']='2d_smile_overlay'
    if tag=='background_blur':
        sigma=r.uniform(3,7)
        bg=cv2.GaussianBlur(im,(0,0),sigma)
        im=(mask*im+(1-mask)*bg).astype('uint8')
        params.update(region='ellipse_exterior_proxy',sigma=sigma)
    if tag=='sharpen':
        g=r.uniform(.5,1.4)
        im=cv2.addWeighted(im,1+g,cv2.GaussianBlur(im,(0,0),1.6),-g,0)
        params['unsharp_gain']=g
    if tag=='caption_compression' or mix:
        # Pre-rendered Chinese caption masks keep the data pipeline independent of Android.
        from PIL import ImageFont,ImageDraw
        a=Image.fromarray(im)
        size=max(9,min(w,h)//13)
        cap=str(r.choice(['今日分享','生活小知识','一起看看','日常记录','实用小技巧']))
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
        ImageDraw.Draw(a).text((w//2,int(h*.82)),cap,font=font,anchor='mm',fill='white',stroke_width=max(1,size//11),stroke_fill='black')
        q=int(r.integers(55,84));im=cv2.imdecode(cv2.imencode('.jpg',np.array(a),[1,q])[1],1)
        params.update(caption=cap,jpeg_quality=q)
    return im,params
def audioedit(y,tag,r,split):
    par={}
    if tag in ['pitch_up','pitch_down','tempo','audio_mix']:
        shift=0 if tag=='tempo' else float(r.uniform(2.4,5.2))*(-1 if tag=='pitch_down' else 1)
        tempo=float(r.choice([.82,.92,1.12,1.21])) if tag in ['tempo','audio_mix'] else 1.
        y=pedalboard.time_stretch(y,16000,stretch_factor=tempo,pitch_shift_in_semitones=shift,high_quality=False,preserve_formants=False).reshape(-1)
        par.update(semitones=shift,rate=tempo)
    if tag in ['timbre_eq','speech_enhance']:
        lo,hi=(350,1200) if tag=='timbre_eq' else (1700,3900)
        gain=float(r.uniform(.8,1.7))
        y=y+gain*signal.sosfilt(signal.butter(3,(lo,hi),btype='bandpass',fs=16000,output='sos'),y)
        par.update(band=[lo,hi],gain=gain)
    if tag.startswith('denoise'):
        mult=.75 if tag.endswith('light') else 2.8
        _,_,z=signal.stft(y,fs=16000,nperseg=512,noverlap=384)
        a=abs(z)
        noise=np.percentile(a,18,axis=1,keepdims=True)
        gain=np.maximum(.08,1-mult*noise/np.maximum(a,1e-8))
        y=signal.istft(z*gain,fs=16000,nperseg=512,noverlap=384)[1][:len(y)]
        par.update(subtraction=mult,algorithm='spectral_subtraction')
    if tag in ['reverb','audio_mix']:
        t=float(r.uniform(.15,.48))
        ir=r.normal(0,1,8000)*np.exp(-np.arange(8000)*6.9/(16000*t))
        ir[:250]=0;ir=ir*.38/np.linalg.norm(ir);ir[0]=1
        y=signal.fftconvolve(y,ir)[:len(y)];par['decay_sec']=t
    if tag=='music':
        m={'train':music[:-12],'val':music[-12:-6],'calib':music[-6:]}[split]
        f=m[int(r.integers(len(m)))]
        bg,sr=sf.read(f,dtype='float32')
        if sr!=16000:bg=signal.resample_poly(bg,16000,sr)
        bg=np.resize(bg,len(y))
        snr=float(r.uniform(6,18));y=y+bg*(np.linalg.norm(y)/np.linalg.norm(bg))*10**(-snr/20)
        par.update(snr=snr,track=f.stem)
    return y/max(1.,abs(y).max()/.99),par
def make(job):
    d,tag=job
    parent=d['sample_id'];uid=tag+'_'+code(parent)
    r=np.random.default_rng(int(code(uid)[:12],16))
    isv=tag in V
    ds='D03' if isv else 'D06'
    # 视觉 D03 统一保存为 JPEG Q=95（与 D01/D02/D07/D08 编码完全一致），彻底消灭 .png vs .jpg 格式捷径
    dest=CLEAN/ds/tag/(uid+('.jpg' if isv else '.flac'))
    dest.parent.mkdir(exist_ok=True,parents=True)
    if isv:
        img=cv2.imread(d['file_path']);im,params=vision(img,tag,r)
        if np.array_equal(img,im):raise ValueError(uid)
        data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
    else:
        y,sr=sf.read(io.BytesIO(Path(d['file_path']).read_bytes()),dtype='float32')
        x,params=audioedit(y,tag,r,d['split'])
        assert sr==16000 and len(x)>=12800 and np.isfinite(x).all() and np.max(abs(x))>.001 and not np.array_equal(x,y)
        buf=io.BytesIO();sf.write(buf,x,sr,format='FLAC');data=buf.getvalue()
        d['extent']=len(x)
    dest.write_bytes(data)
    strength=tag.rsplit('_',1)[1] if tag.startswith(('skin_smoothing','denoise')) else 'not_scaled'
    d.update(sample_id=uid,parent_id=parent,dataset=ds,effect=tag,strength=strength,parameters=json.dumps(params,ensure_ascii=False),sha256=hashed(data),file_path=dest.as_posix())
    return d
def jobs(mode):
    df=pd.read_parquet(CACHE/(mode+'_pick.parquet'))
    df=df[df.dataset.isin(['D01','D02','D04','D05'])].sample(frac=1,random_state=53)
    for y in (0,1):
        rem=df[df.label==y]
        for tag in V if mode=='vision' else A:
            pool=rem
            if tag in V[:4]+['background_blur','visual_mix']:
                pool=pool[pool.source.isin(['LFW','with_id_celeb-df','FaceForensics-DFD','StyleGAN','FFHQ','SFHQ'])]
            elif tag in ('tempo','audio_mix'):
                # 保证经过最大 1.21x 加速后长度仍严格 >= 12800 (0.8s)，实现 0 条短变速例外
                pool=pool[pool.extent>=16000]
            picked=pool.head(500)
            assert len(picked)==500
            rem=rem.drop(picked.index)
            for d in picked.to_dict('records'):yield d,tag
if __name__=='__main__':
    mode=sys.argv[1];rows=[]
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(make,jobs(mode)):
            rows.append(row)
            if len(rows)%1000==0:print(mode,len(rows),flush=True)
    pd.DataFrame(rows).to_parquet(CACHE/(mode+'_edits.parquet'),index=False)
