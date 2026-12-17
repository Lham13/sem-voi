"""Plot error, cost and accepted coverage from the saved price sweep."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot_sweep(sweep):
    rows = [r for r in sweep if r['policy']=='voi']
    alt = [r for r in sweep if r['policy']=='prior_voi']
    gated = [r for r in sweep if r['policy']=='voi_gate']
    navy, teal, amber, grey = '#132E40','#007D73','#BE5729','#708494'
    fig, (ax, b) = plt.subplots(1,2,figsize=(11.6,4.7),gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.08,bottom=.25,right=.97,top=.75,wspace=.28)
    fig.text(.016,.915,'How much is a second SEM view worth?',fontsize=18,weight='bold',color=navy)
    fig.text(.017,.847,'12 regions across 3 specimens   /   Each point uses the same initial low-dwell BSE image per region.',fontsize=10,color=grey)
    x = [float(r['cost_M']) for r in rows]
    for key,label,c,m in [('random_full_pp','Random for primary',grey,'s'),('mae_pp','Primary VOI',teal,'o')]:
        ax.plot(x,[float(r[key]) for r in rows],marker=m,ms=7,linewidth=2,color=c,label=label,alpha=.92)
    ax.plot([float(r['cost_M']) for r in alt],[float(r['mae_pp']) for r in alt],
            marker='D',ms=5,linewidth=1.6,color=amber,label='Training prior (exploratory)')
    ax.set_ylabel('Full-coverage MAE (pp)')
    ax.set_xlabel('Mean cost (million proxy units)')
    ax.legend(loc='best',frameon=False,fontsize=9)
    n = list(range(len(rows)))
    b.bar(n,[float(r['coverage']) for r in rows],color='#d6e9e7',width=.65,label='Primary VOI')
    b.bar(n,[float(r['coverage']) for r in gated],color=amber,width=.42,label='With gate')
    b.set_xticks(n,[f"{float(r['price']):g}" for r in rows])
    b.set_ylabel('Accepted coverage')
    b.set_xlabel('Price (pp per million proxy units)')
    b.set_ylim(0,1.28)
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.set_yticks([0,.25,.5,.75,1])
    b.legend(loc='upper center',ncol=2,frameon=False,fontsize=9)
    for a in (ax,b):
        for edge in ('top','right','left'):
            a.spines[edge].set_visible(False)
        a.spines['bottom'].set_color('#c5d2d9')
        a.tick_params(colors=navy,length=0,pad=7,labelsize=9)
        a.grid(axis='y',color='#e2e9ed')
        a.set_axisbelow(True)
        a.xaxis.label.set_color(navy)
        a.yaxis.label.set_color(navy)
    fig.text(.017,.034,'Costs sum dwell × crop pixels. Identical plans overlap. The optional gate withholds estimates above the risk threshold.',color=grey,fontsize=9)
    return fig

if __name__=='__main__':
    root = Path(__file__).resolve().parent/'results'
    with (root/'sweep.csv').open() as f:
        fig=plot_sweep(list(csv.DictReader(f)))
    fig.savefig(root/'tradeoff.png',dpi=145)
