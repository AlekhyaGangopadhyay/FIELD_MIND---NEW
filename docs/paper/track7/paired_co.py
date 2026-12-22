"""Matched CO predictions on the archived split. High refers to the 50 ppm reference label."""
import sys
from pathlib import Path
import json
import torch
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
gas=HERE.parents[2]/"gas_sensors"
sys.path.insert(0,str(gas))
torch.set_num_threads(1)
previous=json.loads((HERE.parent/"results.json").read_text())["severity"]["co"]
df=pd.read_csv(gas/"data/mine_part2_co_balanced_cgan_corrected.csv")
_,test=train_test_split(df,stratify=df.severity,test_size=.25,random_state=42)
model=joblib.load(gas/"models/severity_co.joblib")
x=test.ppm_noisy.to_numpy()
y=test.severity.to_numpy()
assert np.array_equal(y,np.digitize(test.ppm, [25,50]))
mlp=model.predict(x[:,None])
rule=np.digitize(x,[25,50])
out={}
for name,p in [("rule",rule),("mlp",mlp),("max",np.maximum(rule,mlp))]:
    cm=confusion_matrix(y,p,labels=[0,1,2])
    if name!="max":
        assert cm.tolist()==previous[name]["confusion"]
    out[name]=dict(accuracy=float((p==y).mean()),macro_f1=f1_score(y,p,average="macro"),
        confusion=cm.tolist(),high_recall=float(cm[2,2]/cm[2].sum()),false_high=int(cm[:2,2].sum()),
        missed_high=int(cm[2,:2].sum()),high_precision=float(cm[2,2]/cm[:,2].sum()))
out["rule_by_mlp"]=confusion_matrix(rule,mlp,labels=[0,1,2]).tolist()
print(out)
(HERE/"paired_co.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
