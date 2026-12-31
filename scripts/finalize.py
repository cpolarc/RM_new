from .release import replace,export
from .audit import pages
from pathlib import Path
from collections import Counter
import numpy as np,json

def similar(r,others):
    p=np.array([o['q'] for o in r['objects']])
    for s in others:
        if s['key'][:5]!=r['key'][:5] or len(s['objects'])!=len(r['objects']): continue
        d=np.linalg.norm(p-np.array([o['q'] for o in s['objects']]),axis=-1).mean()
        if d<1.5: return True
    return False

def finalize():
    rows=json.load(open('tmp/selection.json'))+json.load(open('tmp/extra_selection.json'))
    reviews={}; seen=set()
    for f in sorted(Path('tmp/judgments').glob('*.json')):
        group=int(f.stem)
        review=json.load(open(f))
        start=(group-1)*25+1 if group<=31 else 766+(group-32)*25
        assert sorted(review['seen'])==list(range(start,min(start+25,766 if group<=31 else len(rows)+1))),f
        for i in review['seen']:
            assert i not in seen
            seen.add(i)
            reviews[i]=dict(key=rows[i-1]['key'],group=group,rejection=review['reject'].get(str(i)),note=review.get('notes',{}).get(str(i)))
    assert seen==set(range(1,len(rows)+1)),len(seen)
    rejected={k for k,v in reviews.items() if v['rejection']}
    near=set(); accepted=[]
    for r in rows[:500]:
        if r['id'] in rejected:continue
        if similar(r,accepted): near.add(r['id'])
        else: accepted.append(r)
    todo=sorted(near|{i for i in rejected if i<=500})
    changes={}
    for i in todo:
        a=rows[i-1]
        options=[r for r in rows[500:] if r['id'] not in rejected and r['id'] not in changes.values()
                 and r['key'][:3]==a['key'][:3] and not similar(r,accepted)]
        if not options: raise ValueError(f"no reserve for {a['key']}")
        def quality(r):
            v=r['key'][:5]
            gap=min([abs(int(s['key'][6:])-int(r['key'][6:])) for s in accepted if v==s['key'][:5]]+[50])
            return r['score']+.032*min(10,gap)-.65*(gap<2)+.56*(gap==50)-.20*bool(reviews[r['id']]['note'])+.10*(len(r['objects'])==2)
        top=max(options,key=quality)
        changes[i]=top['id']
        accepted.append(top)
    for i in near: reviews[i]['rejection']='同段视频同板数，平均对应角点位移小于 1.5 像素'
    for i,j in changes.items(): reviews[i]['replacement']=j
    final=replace(rows,changes)
    for r in final: reviews[r['review_id']]['released_id']=r['id']
    print('reviewed',len(seen),'initial rejected',sum(i<=500 for i in rejected),'reserve rejected',sum(i>500 for i in rejected),'near',sorted(near))
    print('changes',len(changes),'groups',Counter(r['key'][:5] for r in final))
    print('class overrides',sum(d['cls']!=d['raw_class'] for r in final for d in r['objects']))
    json.dump(changes,open('outputs/replacements.json','w'),indent=2)
    json.dump(reviews,open('outputs/review_log.json','w'),ensure_ascii=False,indent=2)
    json.dump(final,open('tmp/final.json','w'))
    pages([r for r in final if r['id'] in changes],'tmp/replacements')
    export(final,Path('outputs/golden'))
if __name__=='__main__':finalize()
