import json
import pytest

from experiments.depth_reuse.tracking import digest, series

def test_training_receipts(tmp_path):
    cfg={'arm':'ours','total_steps':3}
    sig=digest(cfg)
    def write(name,r): (tmp_path/name).write_text(json.dumps(r))
    write('manifest.json',cfg)
    rows=[dict(g=k,stage=1 if k<=2 else 2,ce=k/3,norm=.2,rows=5,tokens=10,motion=.2) for k in range(1,4)]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write('tip.json',dict(signature=sig,g=2))
    assert set(series(tmp_path,sig))=={'step-1'}
    write('tip.json',dict(signature=sig,g=3))
    write('complete.json',dict(signature=sig,g=3,records=digest(rows)))
    assert set(series(tmp_path,sig))=={'step-1','step-3'}
    write('complete.json',dict(signature=sig,g=3,records='corrupt'))
    with pytest.raises(ValueError):series(tmp_path,sig)
