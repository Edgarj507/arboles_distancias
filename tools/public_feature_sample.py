"""Anonymous public 64 m samples. © OpenStreetMap contributors (ODbL), USGS NAIP."""
import random
import numpy as np
import concurrent.futures
import time
import os
import sys
from collections import Counter
from naip_green_sample import extract_candidates, fetch_chip

def save(rows,path):
    tmp = path + '.partial.npz'
    np.savez_compressed(tmp, x=np.stack([img[:,16:80,16:80] for _,img in rows]),
                        kind=np.array([c.sample_kind for c,_ in rows]),
                        group=np.array([c.course_group for c,_ in rows]))
    os.replace(tmp,path)

if __name__=='__main__':
    greens, neg, _, _ = extract_candidates(sys.argv[1], 2, 5, random.Random(141))
    queues = {0:iter(greens),11:iter(neg[11]),12:iter(neg[12]),13:iter(neg[13])}
    rows = []
    end = time.monotonic() + 1500
    targets = {0:20,11:18,12:50,13:12}
    counts = Counter()
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        while time.monotonic() < end:
            batch = []
            for k in [12,0,12,11,12,13,12,0,12,11]:
                if counts[k]+sum(t==k for t,_ in batch) >= targets[k]:
                    continue
                c=next(queues[k],None)
                if c is not None:
                    batch.append((k,c))
            if not batch:
                break
            for (k,c),img in zip(batch,ex.map(lambda item:fetch_chip(item[1].lat,item[1].lng),batch)):
                if img is not None:
                    rows.append((c,img))
                    counts[k]+=1
            if rows:
                save(rows,sys.argv[2])
            print('sample counts',dict(counts),flush=True)
    if not rows:
        raise RuntimeError('no imagery')
