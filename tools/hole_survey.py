"""Counts, per golf course in a course-copy file (course_copy/build_course_copy.py output), what OpenStreetMap draws:
hole lines, greens and tee boxes. Prints counts only (no course names), grouped:

  - courses with fewer than 9 hole lines: do they have enough greens and tees to join into holes?
  - courses with 10-17 or more than 18 hole lines: one course with lines missing, or several courses,
    and are the courses named (golf:course:name) or numbered twice?

  python3 hole_survey.py <courses.ndjson.gz>
"""
import sys, gzip, json, collections

def kind(f):
    return (f.get('tags') or {}).get('golf')

few = collections.Counter(); many = collections.Counter(); totals = collections.Counter()
for line in gzip.open(sys.argv[1], 'rt', encoding='utf-8'):
    c = json.loads(line)
    feats = c.get('features') or []
    holes = [f for f in feats if kind(f) == 'hole' and f.get('type') == 'way']
    refs = [str((f.get('tags') or {}).get('ref', '')).strip() for f in holes]
    refs = [int(r) for r in refs if r.isdigit() and 1 <= int(r) <= 18]
    greens = sum(1 for f in feats if kind(f) == 'green')
    tees = sum(1 for f in feats if kind(f) == 'tee')
    n = len(holes)
    totals['courses'] += 1
    if n in (9, 18):
        totals['9 or 18 hole lines'] += 1
    elif n < 9:
        totals['under 9 hole lines'] += 1
        few['9+ greens and 9+ tees' if greens >= 9 and tees >= 9 else '9+ greens, under 9 tees' if greens >= 9
            else '1-8 greens' if greens else 'no greens'] += 1
    else:
        totals['10-17 or 19+ hole lines'] += 1
        named = {(f.get('tags') or {}).get('golf:course:name') for f in holes} - {None, ''}
        counts = collections.Counter(refs)
        repeated = sum(1 for v in counts.values() if v > 1)
        if 10 <= n <= 17:
            many['10-17: every number once (one course, lines missing)' if repeated == 0 else '10-17: some numbers twice'] += 1
        else:
            many['19+: courses named in OpenStreetMap' if len(named) >= 2 else '19+: one name or none'] += 1
            many['19+: every number 1-9 drawn at least twice' if all(counts.get(i, 0) >= 2 for i in range(1, 10)) else '19+: some of 1-9 drawn once or never'] += 1
for k, v in totals.items(): print(f'{k}: {v}')
print('-- under 9 hole lines')
for k, v in few.most_common(): print(f'  {k}: {v} ({100 * v / max(1, totals["under 9 hole lines"]):.0f}%)')
print('-- 10-17 or 19+ hole lines')
for k, v in sorted(many.items()): print(f'  {k}: {v}')
