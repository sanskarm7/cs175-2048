"""Pilot: pick TD learning rate. 20k self-play games per alpha; report last-block mean score and 2048 rate."""
import numpy as np, sys, json, time
from g2048 import *
a = float(sys.argv[1]); W = new_weights(); t = time.time()
log = td_train(20000, 5_000_000, a, W, TUPLES, TABS, 2000)
print(json.dumps(dict(alpha=a, sec=round(time.time()-t), score=[round(x) for x in log[:,0]], r2048=[round(x,3) for x in log[:,1]])))
