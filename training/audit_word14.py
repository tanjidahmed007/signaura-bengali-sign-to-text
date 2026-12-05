from __future__ import annotations
import csv, hashlib, json, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix

ROOT=Path('/home/ubuntu/signaura-data/word-images/prepared')
OUT=Path('/home/ubuntu/signaura-bengali-sign-to-text/training/reports'); OUT.mkdir(parents=True,exist_ok=True)
rows=[r for r in csv.DictReader((ROOT/'manifest.csv').open(encoding='utf-8')) if r['source']=='shop14']
classes=sorted({r['class'] for r in rows}); ci={c:i for i,c in enumerate(classes)}
hashes={}; groups=[]; bad=[]; dims=Counter(); modes=Counter()
for r in rows:
 p=ROOT/r['path']
 try:
  data=p.read_bytes(); h=hashlib.sha256(data).hexdigest();
  with Image.open(p) as im: dims[str(im.size)]+=1; modes[im.mode]+=1
 except Exception as e: bad.append({'path':r['path'],'error':str(e)}); h='BAD:'+r['path']
 hashes.setdefault(h,[]).append(r['path']); groups.append(h)
# A duplicate group is kept wholly inside one split. This prevents exact-byte leakage.
rep=Counter(groups)
report={
 'images':len(rows),'classes':len(classes),'class_counts':dict(sorted(Counter(r['class'] for r in rows).items())),
 'min_class':min(Counter(r['class'] for r in rows).values()),'max_class':max(Counter(r['class'] for r in rows).values()),
 'exact_duplicate_groups':sum(1 for v in rep.values() if v>1),'exact_duplicate_images':sum(v-1 for v in rep.values() if v>1),
 'dimensions':dict(dims),'modes':dict(modes),'bad_files':bad,
 'sources':['https://data.mendeley.com/datasets/kyb87r9x2w/1']
}
# Show deterministic 5-fold group-aware stratification feasibility.
y=np.array([ci[r['class']] for r in rows]); g=np.array(groups)
folds=[]
for k,(tr,va) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(rows)),y,g),1):
 folds.append({'fold':k,'train':int(len(tr)),'validation':int(len(va)),'validation_class_counts':dict(sorted(Counter(rows[i]['class'] for i in va).items()))})
report['five_fold_group_split']=folds
(OUT/'word14_eda.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
