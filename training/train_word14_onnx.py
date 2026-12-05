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

ROOT = Path(__file__).parent / "prepared"
OUT = ROOT / "word14-model"
OUT.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cpu")

rows = list(csv.DictReader((ROOT / "manifest.csv").open(encoding="utf-8")))
rows = [r for r in rows if r["source"] == "shop14"]
classes = sorted({r["class"] for r in rows})
ci = {c:i for i,c in enumerate(classes)}
for r in rows: r["y"] = ci[r["class"]]
# Deterministic stratified split; the original archive has no signer metadata.
train, val = [], []
for c in classes:
    rr = [r for r in rows if r["class"] == c]
    rr.sort(key=lambda r: hashlib.sha1(r["path"].encode()).hexdigest())
    cut = max(1, int(len(rr) * .80)); train.extend(rr[:cut]); val.extend(rr[cut:])
print({"images": len(rows), "classes": len(classes), "train": len(train), "val": len(val), "counts": Counter(r["class"] for r in rows)})

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([transforms.Resize((224,224)), transforms.RandomRotation(10), transforms.RandomResizedCrop(224, scale=(.82,1.0)), transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.12), transforms.ToTensor(), transforms.Normalize(mean,std)])
val_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize(mean,std)])
class DS(Dataset):
    def __init__(self, rs, tf): self.rs, self.tf = rs, tf
    def __len__(self): return len(self.rs)
    def __getitem__(self, i):
        r=self.rs[i]
        with Image.open(ROOT / r["path"]) as im: im=im.convert("RGB")
        return self.tf(im), int(r["y"])

train_ds, val_ds = DS(train, train_tf), DS(val, val_tf)
counts = Counter(r["y"] for r in train); weights = [1.0 / counts[r["y"]] for r in train]
sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(train), replacement=True)
tr = DataLoader(train_ds, batch_size=64, sampler=sampler, num_workers=4, pin_memory=False)
va = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=False)

weights_model = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights_model)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.to(DEVICE)
# First adapt the classification head, then fine-tune the complete backbone conservatively.
for p in model.features.parameters(): p.requires_grad = False
opt = torch.optim.AdamW(model.classifier.parameters(), lr=2e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss(label_smoothing=.05)

def run_epoch(loader, train_mode):
    model.train(train_mode); total=correct=loss_total=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        if train_mode: opt.zero_grad(set_to_none=True)
        out=model(x); loss=loss_fn(out,y)
        if train_mode: loss.backward(); opt.step()
        loss_total += float(loss)*len(y); correct += int((out.argmax(1)==y).sum()); total += len(y)
    return loss_total/total, correct/total

def evaluate():
    model.eval(); p=[]; y=[]
    with torch.no_grad():
        for x,t in va: p.append(torch.softmax(model(x),1).numpy()); y.append(t.numpy())
    P=np.concatenate(p); Y=np.concatenate(y); pred=P.argmax(1); s=np.sort(P,axis=1)
    conf=s[:,-1]; margin=s[:,-1]-s[:,-2]
    # Select an abstention threshold on validation only. Target >=98% accepted precision when possible.
    selected=None
    for c in np.arange(.50,.996,.01):
        for m in np.arange(.0,.51,.01):
            mask=(conf>=c)&(margin>=m)
            if mask.sum() >= max(10, int(.15*len(Y))):
                acc=float((pred[mask]==Y[mask]).mean())
                if acc >= .98: selected=(float(c),float(m),acc,float(mask.mean())); break
        if selected: break
    if not selected: selected=(.90,.10,float((pred[conf>=.90]==Y[conf>=.90]).mean()) if (conf>=.90).any() else 0.,float((conf>=.90).mean()))
    return float((pred==Y).mean()), selected

best=(0,None)
for epoch in range(1,9):
    if epoch == 3:
        for p in model.features.parameters(): p.requires_grad=True
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    tl,ta=run_epoch(tr,True); vl,va_acc=run_epoch(va,False); raw,thr=evaluate()
    print(f"epoch {epoch}: train={ta:.4f} val_loss={vl:.4f} val_acc={va_acc:.4f} raw={raw:.4f} accepted={thr}", flush=True)
    if raw > best[0]: best=(raw, {"epoch":epoch,"state":{k:v.cpu() for k,v in model.state_dict().items()},"threshold":thr})

model.load_state_dict(best[1]["state"])
model.eval()
example=torch.zeros(1,3,224,224)
onnx=OUT / "signaura-bangla-word14-mobilenetv3.onnx"
torch.onnx.export(model, example, onnx, input_names=["images"], output_names=["logits"], opset_version=17, dynamic_axes={"images":{0:"batch"},"logits":{0:"batch"}})
labels=[]
for i,c in enumerate(classes):
    rr=next(r for r in rows if r["class"]==c); labels.append({"index":i,"class":c,"bn":rr["bn"],"en":rr["en"]})
(OUT/"labels.json").write_text(json.dumps({"classes":labels,"input":{"size":224,"mean":mean,"std":std},"threshold":{"confidence":best[1]["threshold"][0],"margin":best[1]["threshold"][1],"validation_accepted_precision":best[1]["threshold"][2],"validation_coverage":best[1]["threshold"][3]},"metrics":{"best_validation_accuracy":best[0],"images":len(rows),"train":len(train),"validation":len(val)},"sources":["https://data.mendeley.com/datasets/kyb87r9x2w/1"]},ensure_ascii=False,indent=2),encoding="utf-8")
print("BEST",best[0],"THRESHOLD",best[1]["threshold"],"EXPORTED",onnx)
