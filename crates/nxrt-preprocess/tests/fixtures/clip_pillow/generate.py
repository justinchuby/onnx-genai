from pathlib import Path
import PIL, json,hashlib,struct,math
from PIL import Image
P=Path(__file__).resolve().parent
f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
cases=[]
for name,w,h,edge in [('wide_odd',7,3,8),('tall_odd',3,7,8),('downsample',13,9,6),('narrow',1,9,5)]:
 image=Image.new('RGB',(w,h));image.putdata([((x*71+y*29+17)%256,(x*11+y*103+37)%256,(x*139+y*53+89)%256) for y in range(h) for x in range(w)])
 path=P/(name+'.png');image.save(path)
 # Reopen actual encoded PNG; no intermediate encode after this point.
 image=Image.open(path).convert('RGB')
 scale=min(f32(edge/w),f32(edge/h));nw=min(math.ceil(f32(w*scale)),edge);nh=min(math.ceil(f32(h*scale)),edge)
 resized=image.resize((nw,nh),Image.Resampling.BICUBIC)
 canvas=Image.new('RGB',(edge,edge),(122,116,104));offset=((edge-nw)//2,(edge-nh)//2);canvas.paste(resized,offset)
 cases.append({'name':name,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'width':w,'height':h,'edge':edge,'resized':[nw,nh],'offset':list(offset),'rgb':list(canvas.tobytes())})
(P/'golden.json').write_text(json.dumps({'pillow_version':PIL.__version__,'contract':'Pillow BICUBIC a=-0.5 antialias; float32 PAD_CEIL; floor centered RGB [122,116,104]; RGB /255 mean/std then NCHW','mean':[0.48145466,0.4578275,0.40821073],'std':[0.26862954,0.2613026,0.2757771],'cases':cases},indent=2)+'\n')
print(json.dumps({'status':'actual Pillow executed','version':PIL.__version__,'cases':len(cases),'all_png_bytes':sum((P/(c['name']+'.png')).stat().st_size for c in cases)}))
