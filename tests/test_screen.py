from scripts.screen import risk
from pathlib import Path
import json
def test_alert():
    rows=json.load(open('tmp/selection.json'))
    assert risk(rows[16])>.5
    assert risk(rows[1])<.5
