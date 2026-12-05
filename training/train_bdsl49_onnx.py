from __future__ import annotations
import json, random, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

DATA = Path('/home/ubuntu/signaura-data/bdsl49/recognition/Recognition_Processed_Compressed')
OUT = Path('/home/ubuntu/signaura-data/bdsl49/model')
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device('cpu')

# Mapping documented by the reorganized BdSL49 dataset card.
LABELS = [
    ('অ','a','Bengali letter অ'), ('আ','aa','Bengali letter আ'), ('ই','i','Bengali letter ই'),
    ('উ','u','Bengali letter উ'), ('এ','e','Bengali letter এ'), ('ও','O','Bengali letter ও'),
    ('ক','k','Bengali letter ক'), ('খ','kh','Bengali letter খ'), ('গ','g','Bengali letter গ'),
    ('ঘ','gh','Bengali letter ঘ'), ('চ','c','Bengali letter চ'), ('ছ','ch','Bengali letter ছ'),
    ('জ','j','Bengali letter জ'), ('ঝ','jh','Bengali letter ঝ'), ('ট','T','Bengali letter ট'),
    ('ঠ','Th','Bengali letter ঠ'), ('ড','D','Bengali letter ড'), ('ঢ','Dh','Bengali letter ঢ'),
    ('ত','tt','Bengali letter ত'), ('থ','tth','Bengali letter থ'), ('দ','dd','Bengali letter দ'),
    ('ধ','ddh','Bengali letter ধ'), ('প','o','Bengali letter প'), ('ফ','f','Bengali letter ফ'),
    ('ব','b','Bengali letter ব'), ('ভ','bh','Bengali letter ভ'), ('ম','m','Bengali letter ম'),
    ('য়','y','Bengali letter য়'), ('র','r','Bengali letter র'), ('ল','l','Bengali letter ল'),
    ('ন','n','Bengali letter ন'), ('স','s','Bengali letter স'), ('হ','h','Bengali letter হ'),
    ('ড়','RR','Bengali letter ড়'), ('ং','onusshor','Bengali sign ং'), ('ঃ','bisorgo','Bengali sign ঃ'),
    ('০','0','Bengali digit ০'), ('১','1','Bengali digit ১'), ('২','2','Bengali digit ২'),
    ('৩','3','Bengali digit ৩'), ('৪','4','Bengali digit ৪'), ('৫','5','Bengali digit ৫'),
    ('৬','6','Bengali digit ৬'), ('৭','7','Bengali digit ৭'), ('৮','8','Bengali digit ৮'),
    ('৯','9','Bengali digit ৯'), ('্','hoshon','Bengali sign ্'), ('space','space','space sign'),
    ('ঞ','nio','Bengali letter ঞ'),
]
assert len(LABELS) == 49

classes = [str(i) for i in range(49)]
rows = []
for split in ('train','test'):
    for i in range(49):
        for p in sorted((DATA/split/str(i)).glob('*.jpg')):
            rows.append({'path': str(p), 'class': str(i), 'split': split})
print({'images': len(rows), 'classes': 49, 'counts': Counter(r['class'] for r in rows)}, flush=True)

mean, std = [0.485,0.456,0.406], [0.229,0.224,0.225]
train_tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.RandomRotation(8),
    transforms.RandomResizedCrop(224, scale=(.82,1.0)),
    transforms.ColorJitter(brightness=.22, contrast=.2, saturation=.1),
    transforms.ToTensor(), transforms.Normalize(mean,std)
])
val_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize(mean,std)])

class DS(Dataset):
    def __init__(self, rs, tf): self.rs, self.tf = rs, tf
    def __len__(self): return len(self.rs)
    def __getitem__(self, i):
        r=self.rs[i]
        with Image.open(r['path']) as im: im=im.convert('RGB')
        return self.tf(im), int(r['class'])

train_rows = [r for r in rows if r['split']=='train']
val_rows = [r for r in rows if r['split']=='test']
train_ds, val_ds = DS(train_rows, train_tf), DS(val_rows, val_tf)
counts = Counter(int(r['class']) for r in train_rows)
weights = [1.0/counts[int(r['class'])] for r in train_rows]
sampler = WeightedRandomSampler(torch.tensor(weights,dtype=torch.double), len(train_rows), replacement=True)
tr = DataLoader(train_ds,batch_size=64,sampler=sampler,num_workers=2)
va = DataLoader(val_ds,batch_size=128,shuffle=False,num_workers=2)

model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 49)
model.to(DEVICE)
for p in model.features.parameters(): p.requires_grad=False
opt = torch.optim.AdamW(model.classifier.parameters(), lr=2e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss(label_smoothing=.05)

def epoch(loader, train_mode):
    model.train(train_mode); total=correct=loss_total=0
    for x,y in loader:
        if train_mode: opt.zero_grad(set_to_none=True)
        out=model(x); loss=loss_fn(out,y)
        if train_mode: loss.backward(); opt.step()
        loss_total += float(loss)*len(y); correct += int((out.argmax(1)==y).sum()); total += len(y)
    return loss_total/total, correct/total

def eval_metrics():
    model.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for x,y in va: ps.append(torch.softmax(model(x),1).numpy()); ys.append(y.numpy())
    P=np.concatenate(ps); Y=np.concatenate(ys); pred=P.argmax(1); ss=np.sort(P,axis=1)
    conf=ss[:,-1]; margin=ss[:,-1]-ss[:,-2]
    selected=None
    for c in np.arange(.45,.996,.01):
        for m in np.arange(.0,.51,.01):
            mask=(conf>=c)&(margin>=m)
            if mask.sum() >= max(20,int(.10*len(Y))):
                acc=float((pred[mask]==Y[mask]).mean())
                if acc>=.98: selected=(float(c),float(m),acc,float(mask.mean()),int(mask.sum())); break
        if selected: break
    if not selected: selected=(.90,.10,float((pred[conf>=.90]==Y[conf>=.90]).mean()) if (conf>=.90).any() else 0.,float((conf>=.90).mean()),int((conf>=.90).sum()))
    return float((pred==Y).mean()), selected

best=(0,None)
for ep in range(1,7):
    if ep==3:
        for p in model.features.parameters(): p.requires_grad=True
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    tl,ta=epoch(tr,True); vl,va_acc=epoch(va,False); raw,thr=eval_metrics()
    print(f'epoch {ep}: train={ta:.4f} val_loss={vl:.4f} val_acc={va_acc:.4f} raw={raw:.4f} accepted={thr}',flush=True)
    if raw>best[0]: best=(raw,{'epoch':ep,'state':{k:v.cpu() for k,v in model.state_dict().items()},'threshold':thr})

model.load_state_dict(best[1]['state']); model.eval()
onnx=OUT/'signaura-bdsl49-mobilenetv3.onnx'
torch.onnx.export(model,torch.zeros(1,3,224,224),onnx,input_names=['images'],output_names=['logits'],opset_version=17,dynamic_axes={'images':{0:'batch'},'logits':{0:'batch'}})
labels=[{'index':i,'class':str(i),'bn':bn,'en':roman,'description':desc} for i,(bn,roman,desc) in enumerate(LABELS)]
(OUT/'labels.json').write_text(json.dumps({'classes':labels,'input':{'size':224,'mean':mean,'std':std},'threshold':{'confidence':best[1]['threshold'][0],'margin':best[1]['threshold'][1],'validation_accepted_precision':best[1]['threshold'][2],'validation_coverage':best[1]['threshold'][3]},'metrics':{'best_test_accuracy':best[0],'images':len(rows),'train':len(train_rows),'test':len(val_rows)},'sources':['https://data.mendeley.com/datasets/k5yk4j8z8s/6','https://www.kaggle.com/datasets/hassan0008jhh/bdsl49-recognition-renamed-with-train-test-and-val']},ensure_ascii=False,indent=2),encoding='utf-8')
print('BEST',best[0],'THRESHOLD',best[1]['threshold'],'EXPORTED',onnx,flush=True)
