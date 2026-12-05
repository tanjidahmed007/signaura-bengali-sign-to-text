from __future__ import annotations
import csv, json, random, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix

ROOT=Path('/home/ubuntu/signaura-data/word-images/prepared'); OUT=Path('/home/ubuntu/signaura-data/word-images/prepared/word14-robust-model'); OUT.mkdir(parents=True,exist_ok=True)
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); DEVICE=torch.device('cpu')
rows=[r for r in csv.DictReader((ROOT/'manifest.csv').open(encoding='utf-8')) if r['source']=='shop14']
classes=sorted({r['class'] for r in rows}); ci={c:i for i,c in enumerate(classes)}
# Exact-byte duplicate group IDs prevent the same image from crossing train/validation.
hash_to_gid={}; groups=[]
for r in rows:
 h=hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest(); hash_to_gid.setdefault(h,len(hash_to_gid)); groups.append(hash_to_gid[h])
y=np.array([ci[r['class']] for r in rows]); g=np.array(groups)
train_idx,val_idx=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(np.zeros(len(rows)),y,g))
train=[rows[i] for i in train_idx]; val=[rows[i] for i in val_idx]
for r in rows: r['y']=ci[r['class']]
print({'images':len(rows),'classes':len(classes),'train':len(train),'validation':len(val),'duplicate_groups':len(set(groups)),'train_counts':dict(Counter(r['class'] for r in train))},flush=True)
mean,std=[.485,.456,.406],[.229,.224,.225]
train_tf=transforms.Compose([
 transforms.Resize((256,256)),
 transforms.RandomResizedCrop(224,scale=(.68,1.0),ratio=(.90,1.10)),
 transforms.RandomRotation(15),
 transforms.RandomPerspective(distortion_scale=.16,p=.35),
 transforms.RandomAffine(degrees=0,translate=(.10,.10),scale=(.88,1.08),shear=6),
 transforms.ColorJitter(brightness=.32,contrast=.32,saturation=.20,hue=.025),
 transforms.RandomGrayscale(p=.04),
 transforms.RandomApply([transforms.GaussianBlur(kernel_size=3,sigma=(.1,1.2))],p=.18),
 transforms.ToTensor(),transforms.Normalize(mean,std),
 transforms.RandomErasing(p=.18,scale=(.015,.10),ratio=(.4,2.5),value='random')
])
val_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(mean,std)])
class DS(Dataset):
 def __init__(self,rs,tf): self.rs,self.tf=rs,tf
 def __len__(self): return len(self.rs)
 def __getitem__(self,i):
  r=self.rs[i]
  with Image.open(ROOT/r['path']) as im: im=im.convert('RGB')
  return self.tf(im),int(r['y'])
trds,vads=DS(train,train_tf),DS(val,val_tf)
counts=Counter(r['y'] for r in train); sampler=WeightedRandomSampler(torch.tensor([1/counts[r['y']] for r in train],dtype=torch.double),len(train),replacement=True)
# PIL/torchvision augmentation can segfault in sandbox multiprocessing workers;
# single-process loading is slower but deterministic and stable for retraining.
tr=DataLoader(trds,batch_size=64,sampler=sampler,num_workers=0); va=DataLoader(vads,batch_size=128,shuffle=False,num_workers=0)
model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT); model.classifier[3]=nn.Linear(model.classifier[3].in_features,len(classes)); model.to(DEVICE)
for p in model.features.parameters(): p.requires_grad=False
opt=torch.optim.AdamW(model.classifier.parameters(),lr=1.5e-3,weight_decay=2e-4); loss_fn=nn.CrossEntropyLoss(label_smoothing=.08)
def run(loader,training):
 model.train(training); total=correct=loss_sum=0
 for x,yb in loader:
  if training: opt.zero_grad(set_to_none=True)
  out=model(x); loss=loss_fn(out,yb)
  if training: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
  loss_sum+=float(loss)*len(yb); correct+=int((out.argmax(1)==yb).sum()); total+=len(yb)
 return loss_sum/total,correct/total
def evaluate():
 model.eval(); pp=[]; yy=[]
 with torch.no_grad():
  for x,yb in va: pp.append(torch.softmax(model(x),1).numpy()); yy.append(yb.numpy())
 P=np.concatenate(pp); Y=np.concatenate(yy); pred=P.argmax(1); s=np.sort(P,axis=1); conf=s[:,-1]; margin=s[:,-1]-s[:,-2]
 best=None
 for c in np.arange(.35,.996,.01):
  for m in np.arange(0,.51,.01):
   mask=(conf>=c)&(margin>=m)
   if mask.sum()>=max(20,int(.20*len(Y))):
    acc=float((pred[mask]==Y[mask]).mean())
    if acc>=.98: best=(float(c),float(m),acc,float(mask.mean()),int(mask.sum())); break
  if best: break
 if not best: best=(.90,.10,float((pred[conf>=.90]==Y[conf>=.90]).mean()) if (conf>=.90).any() else 0.,float((conf>=.90).mean()),int((conf>=.90).sum()))
 return P,Y,pred,best
best_raw=0; best_state=None; best_info=None
for ep in range(1,9):
 if ep==3:
  for p in model.features.parameters(): p.requires_grad=True
  opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=2e-4)
 tl,ta=run(tr,True); vl,va_acc=run(va,False); P,Y,pred,thr=evaluate(); raw=float((pred==Y).mean())
 print(f'epoch {ep}: train={ta:.4f} val={va_acc:.4f} raw={raw:.4f} accepted={thr}',flush=True)
 if raw>best_raw: best_raw=raw; best_state={k:v.cpu() for k,v in model.state_dict().items()}; best_info=(ep,thr,P,Y,pred)
model.load_state_dict(best_state); model.eval(); P,Y,pred,thr=evaluate();
report=classification_report(Y,pred,target_names=classes,output_dict=True,zero_division=0)
cm=confusion_matrix(Y,pred).tolist()
torch.onnx.export(model,torch.zeros(1,3,224,224),OUT/'signaura-bangla-word14-robust.onnx',input_names=['images'],output_names=['logits'],opset_version=17,dynamic_axes={'images':{0:'batch'},'logits':{0:'batch'}})
labels=[]
for i,c in enumerate(classes):
 r=next(x for x in rows if x['class']==c); labels.append({'index':i,'class':c,'bn':r['bn'],'en':r['en']})
meta={'classes':labels,'input':{'size':224,'mean':mean,'std':std},'threshold':{'confidence':thr[0],'margin':thr[1],'validation_accepted_precision':thr[2],'validation_coverage':thr[3]},'metrics':{'duplicate_safe_holdout_accuracy':best_raw,'train':len(train),'validation':len(val),'exact_duplicate_images_removed_from_cross_split':len(rows)-len(set(groups)),'classwise':report},'confusion_matrix':cm,'sources':['https://data.mendeley.com/datasets/kyb87r9x2w/1'],'split':'StratifiedGroupKFold fold 1; exact-byte duplicate groups kept together'}
(OUT/'labels.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'evaluation.json').write_text(json.dumps({'metrics':meta['metrics'],'threshold':meta['threshold'],'confusion_matrix':cm},ensure_ascii=False,indent=2),encoding='utf-8')
print('EXPORTED',OUT/'signaura-bangla-word14-robust.onnx','RAW',best_raw,'THRESHOLD',thr,flush=True)
