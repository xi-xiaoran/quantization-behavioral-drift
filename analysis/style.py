import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
def setup():
    mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6.8,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.linewidth':0.6,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.minor.width':0.4,'ytick.minor.width':0.4,
        'xtick.major.size':3,'ytick.major.size':3,'xtick.minor.size':1.6,'ytick.minor.size':1.6,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.5,'axes.axisbelow':True,
        'legend.frameon':False,'lines.linewidth':1.2,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02})
# perturbation colours (fixed throughout)
PC={'gptq':'#2a78d6','awq':'#E64B35','rtn':'#00A087','noise':'#7E6148'}
# condition colours: reused-label conditions in blue family, pools sequential, open vocabulary grey
CC={'letters':'#1b4f9c','sharedwords':'#2a78d6','pool5':'#6aaed6','pool20':'#f2a65a','pool80':'#e0702b','pool200':'#b23a1c','openvocab':'#555555','digit':'#00A087','nondigit':'#7E6148'}
def minor(ax,x=True,y=True):
    if x: ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if y: ax.yaxis.set_minor_locator(AutoMinorLocator(2))
