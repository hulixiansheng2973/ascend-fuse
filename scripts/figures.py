"""Render figures from the recorded CSV files; only the plotting machine needs matplotlib."""
import argparse
import csv
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


def readcsv(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


INK,GRAY,GRID,BLUE,TEAL="#142C44","#4B6276","#DFE7ED","#436295","#008374"
def frame(title,subtitle):
    fig=plt.figure(figsize=(12,6.5),facecolor="white")
    fig.text(.065,.91,title,fontsize=20,fontweight="bold",color=INK)
    fig.text(.066,.852,subtitle,fontsize=11,color=GRAY)
    return fig


def decorate(ax):
    ax.grid(axis="y",color=GRID,linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8,colors=GRAY)
    for k in ("top","left","right"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def micro(root,dest):
    rows=[r for r in readcsv(root/"summary.csv") if r["hidden"]=="1024" and r["dtype"]=="bfloat16"]
    rows.sort(key=lambda r:int(r["rows"]))
    prof=readcsv(root/"traces/summary.csv")
    fig=frame("一个调用，两种时间尺度","Qwen3-0.6B    /    Ascend 910B2    /    BF16    /    H = 1024    /    单位为微秒")
    ax,bx=fig.add_axes([.075,.25,.40,.45]),fig.add_axes([.57,.25,.39,.45])
    for axis in (ax,bx):
        decorate(axis)
    ax.set_title("流上每次调用耗时",loc="left",pad=18,fontsize=13,fontweight="bold",color=INK)
    bx.set_title("Profiler 内核时长之和",loc="left",pad=18,fontsize=13,fontweight="bold",color=INK)
    for path,clr,offset in [("split",BLUE,-.18),("fused",TEAL,.18)]:
        y=[float(r["event_"+path+"_us"]) for r in rows]
        ax.plot(range(8),y,color=clr,marker="o",lw=2.2,label=path,ms=6)
        ax.plot(range(8),[float(r["event_"+path+"_p95_us"]) for r in rows],color=clr,ls=":",lw=1.6)
        marks=[(1,"dense"),(128,"dense"),(2048,"dense"),(128,"strided")]
        ys=[float(next(r for r in prof if (int(r["rows"]),r["layout"],r["path"])==(n,k,path))["kernel_sum_median_us"])
            for n,k in marks]
        bars=bx.bar([i+offset for i in range(4)],ys,.33,color=clr)
        bx.bar_label(bars,fmt="%.2f",padding=4,fontsize=9,color=INK)
    ax.set_xticks(range(8),[r["rows"] for r in rows])
    ax.set_ylim(0,104)
    bx.set_ylim(0,38)
    bx.set_xticks(range(4),["1","128","2048","128\n非连续"])
    ax.set_xlabel("输入行数 N（等距类别）",color=GRAY,labelpad=10)
    bx.set_xlabel("输入行数 N",color=GRAY,labelpad=1)
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=3,label="split"),Line2D([],[],color=TEAL,lw=3,label="fused"),
                        Line2D([],[],color=GRAY,lw=1.6,ls=":",label="左图 P95")],
               loc="upper right",bbox_to_anchor=(.97,.98),frameon=False,ncol=3,fontsize=10)
    fig.text(.066,.048,"左图实线为 100 个批均值的中位数，每批 10 次。右图统计 20 次调用的中位数，包含非连续布局的额外内核。",color=GRAY,fontsize=10)
    fig.savefig(dest/"operator.png",dpi=175)
    plt.close(fig)


def model_plot(root,dest):
    fig=frame("两次独立运行中的逐轮时延变化","每个点为同一轮中两条路径的总时延降幅，正值表示后者更快。每次运行各 10 轮。")
    ax=fig.add_axes([.25,.22,.70,.55])
    decorate(ax)
    ax.grid(axis="y",visible=False)
    ax.grid(axis="x",color=GRID)
    ax.axvline(0,color=GRAY,lw=1)
    pairs=[("native","cross_fused"),("cross_split","cross_fused"),("split","fused")]
    for i,(exp,clr,sign,label) in enumerate([("model",BLUE,1,"首轮"),("confirm",TEAL,-1,"复测")]):
        rows=readcsv(root/exp/"model_raw.csv")
        for j,(a,b) in enumerate(pairs):
            def times(p):
                return {r["round"]:float(r["total_ms"]) for r in rows if r["path"]==p}
            x,y=times(a),times(b)
            pts=[100*(1-y[k]/x[k]) for k in x]
            y0=j+sign*.145
            ax.hlines(y0,min(pts),max(pts),color=clr,alpha=.5,lw=1.25)
            ax.scatter(pts,[y0]*10,s=34,alpha=.52,color=clr,edgecolors="none",label=label if not j else None)
            ratio=100*(1-median(y.values())/median(x.values()))
            ax.vlines(ratio,y0-.097,y0+.097,color=clr,lw=2.5)
            ax.text(max(pts)+.25,y0,f"{ratio:.2f}%",color=clr,va="center",fontweight="bold",fontsize=10)
    ax.set_yticks(range(3),["完整适配\nnative → cross_fused","跨层两处融合\ncross_split → cross_fused","仅 Attention 后融合\nsplit → fused"],fontsize=11)
    ax.set_ylim(-.52,2.52)
    ax.set_xlim(-1,14)
    ax.set_xticks(range(0,15,2),[f"{i}%" for i in range(0,15,2)])
    ax.legend(frameon=False,loc="upper right",ncol=2)
    fig.text(.066,.083,"竖线和数字按两条路径各自的时延中位数计算。完整适配同时改变了归一化实现和残差传递方式。",color=GRAY,fontsize=10)
    fig.text(.066,.042,"单请求，输入 128 个 token，固定生成 16 个 token。计时包含缓存更新和设备端贪心选词。",color=GRAY,fontsize=10)
    fig.savefig(dest/"model.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",nargs="?",type=Path,default=Path("results"))
    args=p.parse_args()
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((s for s in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC","WenQuanYi Zen Hei"] if s in available),None)
    if not font:
        raise SystemExit("Install Noto Sans CJK SC or Microsoft YaHei for Chinese plots")
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False})
    dest=args.root/"figures"
    dest.mkdir(exist_ok=True,parents=True)
    micro(args.root,dest)
    model_plot(args.root,dest)
