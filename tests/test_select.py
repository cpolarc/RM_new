from scripts.select_samples import quota, pick
def test_quota():
    cells=[str(d)+c+n for c in 'rb' for n in '1347' for d in '235']
    assert sum(quota(k) for k in cells)==500
    for c in 'rb':
        assert sum(quota(k) for k in cells if k[1]==c)==250
def test_pick():
    rows=[dict(key=f'5r1_1_{i:04}',score=.8,objects=[{}]) for i in range(30)]
    got=pick(rows,10)
    assert len(set(r['key'] for r in got))==10
    assert any(r['key'].endswith('0000') for r in got)
