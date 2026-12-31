from delivery.guide import metric_rows,video_rows,speed_rows
from delivery.bundle import get
from pathlib import Path

def test_human_readable_report():
    v=get('tmp/runs/probes/motion/ep54_verify/summary.json')
    rows=metric_rows(v)
    assert '实拍' in rows and '仿真' in rows and '1433' in rows and '99.75%' in rows
    assert '0.376' in rows
    lat={'cuda':dict(end_to_end_ms={'p50':1.333,'p95':2.676},n=500)}
    assert '1.333' in speed_rows(lat) and '2.676' in speed_rows(lat)
    data=get('tmp/runs/early_reaudit.json')
    table=video_rows(data)
    assert '红 7' in table and '蓝 4' in table
    assert '00:16' in table and '00:32' in table
