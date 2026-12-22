"""Methane augmentation ablation. Only the source portion is used as input.
Run python -B docs/paper/track7/augmentation.py in a trusted checkout.
"""
import json
from pathlib import Path
import sys
import platform
import hashlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import torch

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2]/"gas_sensors"/"data"
sys.path.insert(0, str(DATA))
import gan_generate_ch4 as gen

def labels(v):
    return np.digitize(v, [10000,15000])

def metrics(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2])
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average="macro"),
                high_recall=float(cm[2,2]/cm[2].sum()),false_high=int(cm[:2,2].sum()),
                missed_high=int(cm[2,:2].sum()),confusion=cm.tolist())

def fold(seed,raw,x):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    c=raw.ppm.to_numpy()
    bands=raw.severity.to_numpy(int)
    g=np.unique(c)
    train,test=train_test_split(g,stratify=labels(g),test_size=.25,random_state=seed)
    i=np.flatnonzero(np.isin(c,train))
    j=np.flatnonzero(np.isin(c,test))
    assert not np.intersect1d(c[i],c[j]).size and len(i)+len(j)==len(raw)
    features=np.column_stack([raw.pct,c,x])
    scaler=StandardScaler().fit(features[i])
    G=gen.train_cgan(scaler.transform(features[i]),bands[i])
    sigma=max(10.,np.std(x[i]-c[i]))
    bounds=[0,1.25,1.875,2.50]
    generated=[]
    for band in range(3):
        n=int((bands[i]==band).sum())
        pct=gen.synthesize(G,scaler,band,3,n)[:,0]
        generated.append(10000.*np.clip(pct,*bounds[band:band+2]))
    extra=np.concatenate(generated)
    obs=np.maximum(0.,extra+rng.normal(0.,sigma,len(extra)))
    boot=rng.choice(i,size=len(i),replace=True)
    y=labels(c[j])
    scores={"rule":metrics(y,labels(x[j]))}
    for key,tx,tc in [("source",x[i],c[i]),("bootstrap",np.r_[x[i],x[boot]],np.r_[c[i],c[boot]]),
                      ("cgan",np.r_[x[i],obs],np.r_[c[i],extra])]:
        tree=DecisionTreeClassifier(max_leaf_nodes=3,random_state=seed).fit(tx[:,None],labels(tc))
        scores[key]=metrics(y,tree.predict(x[j,None]))
        scores[key]["thresholds"]=sorted(tree.tree_.threshold[tree.tree_.feature>=0].tolist())
    return dict(seed=seed,train_groups=len(train),test_groups=len(test),train_rows=len(i),test_rows=len(j),
                test_concentrations=sorted(test.tolist()),sigma=float(sigma),generated_rows=len(extra),
                generated_exact_test_ppm=int(np.isin(extra,test).sum()),scores=scores)

if __name__=="__main__":
    torch.set_num_threads(1)
    src=DATA/"mine_part2_bands.csv"
    noisy=DATA/"mine_part2_ch4_balanced_cgan_corrected.csv"
    raw=pd.read_csv(src).query("gas=='CH4'").reset_index(drop=True)
    first=pd.read_csv(noisy,nrows=len(raw))
    assert len(raw)==30000 and np.array_equal(first.ppm,raw.ppm)
    report=dict(versions=dict(python=platform.python_version(),torch=torch.__version__,
                    sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (src,noisy,Path(gen.__file__))},
                folds=[])
    for seed in (17,42,73):
        item=fold(seed,raw,first.ppm_noisy.to_numpy())
        report["folds"].append(item)
        print(seed,item["test_rows"],{k:round(v["accuracy"],5) for k,v in item["scores"].items()},flush=True)
        (OUT/"augmentation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
