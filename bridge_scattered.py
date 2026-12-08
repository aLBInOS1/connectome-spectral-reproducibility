"""Check which scattered contact sets contain the bridge of the Fiedler cluster."""
import json
from pathlib import Path

from regional_undercount import CSV_NAME, load_contacts, random_support
from sparse_modes import ROOT
import numpy as np


def main():
    data=ROOT/"data"
    out=ROOT/"results"
    meta=json.loads((out/"regional_undercount.json").read_text(encoding="utf-8"))
    links=np.array(meta["cut"]["cut_endpoints"],dtype=np.int64)
    labels=np.load(data/"flywire_t1_labels.npy",allow_pickle=False)
    i,j,w,region,codes=load_contacts(data/CSV_NAME,labels)
    del region,codes
    left,right=np.searchsorted(labels,links[0])
    rows=np.flatnonzero(((i==left)&(j==right)) | ((j==left)&(i==right)))
    if len(rows)!=1 or w[rows[0]]!=1:
        raise ArithmeticError("The bridge must correspond to one recorded contact")
    cumulative=np.cumsum(w,dtype=np.int64)
    total=meta["total_weight"]
    number=meta["n_random"]
    base=meta["random_seed"]
    mass=meta["matched_weight"]
    seeds=[]
    for seed in range(base,base+number):
        contacts,count=random_support(cumulative,total,mass,seed)
        if rows[0] in contacts:
            seeds.append(seed)
    answer={"bridge":[str(x) for x in links[0]],"n_scattered":number,
            "bridge_inclusion_probability":mass/total,"matched_sets_containing_bridge":seeds}
    (out/"bridge_scattered.json").write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8")
    print(answer,flush=True)


if __name__=="__main__":
    main()
