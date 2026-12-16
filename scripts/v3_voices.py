"""Local Mandarin synthesis for the small v3 pool; no recordings sent to providers."""
import sys,pathlib,ctypes as c,os,hashlib
import numpy as np,soundfile as sf
root=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'.cache/v3pkgs'))
raw=root/'01_raw_v3'
def sentences():
    seen=set()
    with (raw/'AISHELL-1/aishell_transcript_v0.8.txt').open(encoding='utf8') as f:
        for line in f:
            cols=line.split()
            if len(cols)<2:continue
            key,text=cols[0],''.join(cols[1:])
            if 12<=len(text)<=24 and all('\u4e00'<=ch<='\u9fff' for ch in text) and text not in seen:
                seen.add(text)
                yield key,text
def espeak():
    import espeakng_loader as es
    lib=es.load_library()
    sr=lib.espeak_Initialize(2,0,os.fsencode(str(pathlib.Path(es.get_data_path()).parent)),0)
    if sr<0 or lib.espeak_SetVoiceByName(b'cmn')!=0:raise RuntimeError('Mandarin eSpeak unavailable')
    buf=[]
    @c.CFUNCTYPE(c.c_int,c.POINTER(c.c_short),c.c_int,c.c_void_p)
    def ondata(w,n,e):
        if w and n:buf.append(c.string_at(w,n*2))
        return 0
    lib.espeak_SetSynthCallback(ondata)
    lib.espeak_Synth.argtypes=[c.c_char_p,c.c_size_t,c.c_uint,c.c_int,c.c_uint,c.c_uint,c.c_void_p,c.c_void_p]
    def say(t,i,keepalive=ondata):
        buf.clear()
        lib.espeak_SetParameter(1,155+10*(i%5),0)
        data=t.encode()
        if lib.espeak_Synth(data,len(data)+1,0,1,0,1,None,None):raise RuntimeError('eSpeak failed')
        return np.frombuffer(b''.join(buf),'<i2'),sr
    return say
def vits():
    import sherpa_onnx as s
    d=raw/'vits-zh-hf-fanchen-C'
    net=s.OfflineTtsVitsModelConfig(model=str(next(d.glob('*.onnx'))),lexicon=str(d/'lexicon.txt'),tokens=str(d/'tokens.txt'))
    cfg=s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(vits=net,num_threads=1))
    tts=s.OfflineTts(cfg)
    def say(t,i):
        audio=tts.generate(t,sid=i%tts.num_speakers,speed=0.92+0.05*(i%5))
        return np.asarray(audio.samples),audio.sample_rate
    return say
def kokoro():
    """现代多音色中文神经 TTS（Kokoro v1.1-zh，sid 45..102 为 58 个原生中文音色），完全留作 D08 盲测。"""
    import sherpa_onnx as s
    d=raw/'kokoro-multi-lang-v1_1'
    net=s.OfflineTtsKokoroModelConfig(
        model=str(d/'model.onnx'),
        voices=str(d/'voices.bin'),
        tokens=str(d/'tokens.txt'),
        data_dir=str(d/'espeak-ng-data'),
        dict_dir=str(d/'dict'),
        lexicon=f"{d/'lexicon-us-en.txt'},{d/'lexicon-zh.txt'}",
    )
    cfg=s.OfflineTtsConfig(
        model=s.OfflineTtsModelConfig(kokoro=net,num_threads=2),
        rule_fsts=f"{d/'phone-zh.fst'},{d/'date-zh.fst'},{d/'number-zh.fst'}",
    )
    tts=s.OfflineTts(cfg)
    def say(t,i):
        sid=45+(i%58)
        audio=tts.generate(t,sid=sid,speed=0.90+0.05*(i%5))
        return np.asarray(audio.samples,dtype=np.float32),audio.sample_rate
    return say
if __name__=='__main__':
    for name,n,lo,hi,init in [('espeak_heldout',625,500,600,espeak),('vits_train',1500,100,400,vits),('kokoro_heldout',450,650,850,kokoro)]:
        if len(sys.argv)>1 and name!=sys.argv[1]:continue
        out=raw/name;out.mkdir(exist_ok=True)
        say=init()
        k=0
        for key,text in sentences():
            if not lo<=int(key[7:11])<hi:continue
            sp_tag=(45+(k%58)) if name=='kokoro_heldout' else (k%187)
            dest=out/(key+'_'+str(sp_tag)+'.flac')
            if len(sys.argv)>3 and k%int(sys.argv[3])!=int(sys.argv[2]):
                k+=1
                if k==n:break
                continue
            if not dest.exists():
                wav,sr=say(text,k)
                if len(wav)<sr or np.max(np.abs(wav))<0.005:raise ValueError(key)
                sf.write(str(dest)+'.tmp',wav,sr,format='FLAC')
                pathlib.Path(str(dest)+'.tmp').replace(dest)
            k+=1
            if k%50==0:print(name,k,flush=True)
            if k==n:break
        print('done',name,k,flush=True)
