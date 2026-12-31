"""Plot the preliminary tests using model marks. The figure number in this filename belongs to the original draft. Run python3 -I -B audit/figure4.py OUTPUT.png"""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent.parent
with (base/'expected/blind_tests.csv').open() as h:
    tests=[r for r in csv.DictReader(h) if r['eye'] and r['program'] and not int(r['turned'])]
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.axisbelow':True,'axes.linewidth':.7})
fig,axs=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True)
x=np.linspace(4,8,50)
for i,ax in enumerate(axs):
    ax.fill_between(x,x*.95,x*1.05,color='#dfe6ea',lw=0)
    ax.plot(x,x,color='#596873',lw=.8,zorder=1)
    for yes in (1,0):
        points=[(float(r['eye']),float(r['program'])) for r in tests if int(r['test'])==i+1 and int(r['answer'])==yes]
        if points:
            xx,yy=zip(*points)
            ax.scatter(xx,yy,s=26,marker='o' if yes else 'D', edgecolors='#194c66' if yes else '#a03f13',
                facecolors='#236282' if yes else 'none',linewidths=1,zorder=2,alpha=.87,
                label='Accepted' if yes else 'Rejected')
    ax.set_xlim(4,8)
    ax.set_ylim(4,8)
    ax.set_xticks(range(4,9))
    ax.set_yticks(range(4,9))
    ax.set_aspect('equal')
    ax.grid(lw=.5,c='#e1e4e6')
    ax.spines[['right','top']].set_visible(False)
    ax.set_title(('A   First test','B   Second test')[i],loc='left',size=10,weight='bold',pad=8)
    ax.set_xlabel('Spacing from preliminary marks (mm)',labelpad=5)
axs[0].set_ylabel('Program estimate (mm)')
axs[1].legend(frameon=False,loc='lower right',fontsize=8,handletextpad=.3)
fig.subplots_adjust(left=.085,right=.974,bottom=.168,top=.88,wspace=.15)
fig.savefig(sys.argv[1],dpi=400,facecolor='white')
