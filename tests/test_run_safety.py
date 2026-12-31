import pytest
from train_quad.run_safety import fresh_evaluation

def test_refuse_stale_outputs(tmp_path):
    p=tmp_path/'sweep'
    fresh_evaluation(p)
    fresh_evaluation(p)
    (p/'results.json').write_text('[]')
    with pytest.raises(FileExistsError):fresh_evaluation(p)
    assert (p/'results.json').read_text()=='[]'
