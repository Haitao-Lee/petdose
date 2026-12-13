"""Frozen low-dose conditional risk correction."""
import numpy as np

def bins(ordinary,foreground,density):
    # Both doses are in units of the fixed foreground cutoff.
    a=np.clip(16+5*np.log2(ordinary+.0625),0,43).astype(np.int32)
    b=np.clip(8+4*np.log2((foreground+.125)/(ordinary+.125)),0,27).astype(np.int32)
    c=np.digitize(density,[1,4,10,18,24,28])
    return (a*28+b)*7+c

def design(raw,initial,ordinary,foreground,density,cutoff):
    u=np.clip((np.maximum(raw,ordinary)/raw.max()-.035)/.11,0,1)
    mix=1-u*u*(3-2*u)
    return initial,mix,bins(ordinary/cutoff,foreground/cutoff,density),ordinary+.125*cutoff,cutoff

def apply(design_data,table):
    initial,mix,index,denom,cutoff=design_data
    proposal=np.maximum(0,denom*table[index]-.125*cutoff)
    return (initial+mix*(proposal-initial)).astype(np.float32)
