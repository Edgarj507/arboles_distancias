"""64 m anonymous OSM feature samples. © OpenStreetMap contributors (ODbL), USGS NAIP."""
import random
import numpy as np
from naip_green_sample import extract_candidates, collect_samples

if __name__ == '__main__':
    import sys
    from collections import Counter
    greens, neg, _, _ = extract_candidates(sys.argv[1], 2, 5, random.Random(141))
    rows = []
    for queue, target in [(neg[12],100),(greens,40),(neg[11],35),(neg[13],25)]:
        got, _ = collect_samples(queue,target,4)
        rows.extend(got)
        print('samples',len(rows),flush=True)
    if not rows:
        raise RuntimeError('no imagery')
    np.savez_compressed(sys.argv[2], x=np.stack([img[:,16:80,16:80] for _,img in rows]),
                        kind=np.array([c.sample_kind for c,_ in rows]),
                        group=np.array([c.course_group for c,_ in rows]))
    print(Counter(c.sample_kind for c,_ in rows))
