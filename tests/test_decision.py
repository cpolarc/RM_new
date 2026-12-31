from delivery.decision import summarize_pairs,make_csv
import pytest,csv

def test_pair_units_and_comparison_csv(tmp_path):
    pairs={str(i):dict(overall=dict(gt=300 if i else 600,tp=297 if i else 594,fp=0,fn=3 if i else 6,
         mean_px=.18,map50_95=.825,p95_px=.77,f1=.995)) for i in [0,20,40]}
    out=summarize_pairs(pairs)
    assert out['20']['gt']==300 and out['0']['tp']==594 and out['40']['f1']==.995
    with pytest.raises(ValueError):summarize_pairs(dict(pairs,**{'0':{'overall':dict(pairs['0']['overall'],gt=9)}}))
    records=[dict(name='test',id='one',map=.99,error=.3,dim=1.,blur=.9,down2=1.,bright=.93,sim=.9,width=960,epoch=17,
              ms=1.2,p95=1.3,threshold=.25,errors=0)]
    make_csv(tmp_path/'test.csv',records,{'one':pairs},'one')
    with (tmp_path/'test.csv').open(encoding='utf-8-sig') as f:content=list(csv.reader(f))
    assert len(content)==2 and len(content[0])==len(content[1])
    assert '0.995' in content[1] and 'one' in content[1]
