"""Create the v6 paper figure from the reported regional and scattered results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parent
BLUE="#254b70"
ORANGE="#9c491e"
GREY="#54595e"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"figures"/"regional_result.png")
    arg=parser.parse_args()
    base=arg.results
    meta=json.loads((base/"regional_undercount.json").read_text(encoding="utf-8"))
    with (base/"regional_undercount.csv").open(encoding="utf-8",newline="") as src:
        regions=list(csv.DictReader(src))
    combined = base / "scattered_direct_all.json"
    files = [combined] if combined.exists() else sorted(base.glob("scattered_direct_*.json"))
    random=[row for file in files
            for row in json.loads(file.read_text(encoding="utf-8"))]
    if len(random)!=64 or len({r["seed"] for r in random})!=64:
        raise ValueError("The complete set of 64 direct scattered controls is required")
    budget=np.array(meta["budget"])
    upper=np.array([max(float(x["upper"]) for x in regions if x["kind"]=="neuropil"
                         and x["support_id"]!="LA_L" and int(x["budget"])==b) for b in budget])
    left=np.array([r["direct_loss"] for r in sorted(meta["direct"],key=lambda x:x["budget"])
                   if r["support_id"]=="LA_L"])
    uniform=budget/meta["total_weight"]
    plt.rcParams.update({
        "font.family":["Times New Roman","DejaVu Serif"], "font.size":11,
        "mathtext.fontset":"stix", "axes.linewidth":.75,
    })
    fig,(a,b)=plt.subplots(1,2,figsize=(6.55,3.37))
    for label,values,marker,col,style in (
        ("Левая ламина",left,"D",BLUE,"-"),
        ("Равномерно",uniform,"o",GREY,"--"),
        ("Другие области, верхняя граница",upper,"v",ORANGE,":"),
    ):
        a.plot(budget/1000,100*values,marker=marker,ms=4.8,c=col,ls=style,lw=1.25,zorder=3,label=label)
    a.set_xticks(budget/1000,["10","25","50"])
    a.set_yscale("log")
    a.set_ylim(1e-4,15)
    a.set_xlim(6,54)
    a.set_title("(а) Анатомические области",loc="left")
    a.set_ylabel("Падение связности, %")
    a.set_xlabel("Суммарный недоучёт, тыс. ед. веса")
    a.grid(axis="y",alpha=.23)
    values=np.sort([100*r["direct_loss"] for r in random])
    b.step(values,np.arange(1,len(values)+1)/len(values),where="post",color=BLUE,lw=1.3)
    b.axvline(100*uniform[-1],c=GREY,ls="--",lw=1.1)
    b.set_xscale("log")
    b.set_xlim(min(0.001,values.min()*.9),max(.15,values.max()*1.25))
    b.set_ylim(0,1.04)
    b.set_yticks([0,.25,.5,.75,1],["0","0,25","0,50","0,75","1"])
    b.set_title("(б) Случайные наборы",loc="left")
    b.set_xlabel("Падение связности, %")
    b.set_ylabel("Доля выборки")
    b.yaxis.set_label_coords(-.18,.5)
    b.grid(alpha=.21)
    a.set_axisbelow(True)
    b.set_axisbelow(True)
    handles,_=a.get_legend_handles_labels()
    fig.legend(handles=handles,ncol=3,loc="lower center",frameon=False,bbox_to_anchor=(.50,.005),
               fontsize=9.7,handletextpad=.45,columnspacing=1.1)
    fig.subplots_adjust(left=.117,right=.989,bottom=.235,top=.88,wspace=.50)
    arg.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(arg.out,dpi=420,facecolor="white")


if __name__=="__main__":
    main()
