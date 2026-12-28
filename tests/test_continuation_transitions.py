import numpy as np
import pytest


def test_matching_requires_the_same_reference_position_at_two_distinct_stages():
    from experiments.loop_continuation.transitions import compare
    def scores(m):
        s=-np.ones(16)
        s[m]=s[15]=1.
        return s
    rows={(3,1):dict(first=True,final=False,pos=4),(10,1):dict(first=False,final=True,pos=4),
          (4,2):dict(first=True,final=False,pos=4),(10,2):dict(first=False,final=True,pos=3),
          (10,3):dict(first=True,final=True,pos=2),(9,4):dict(first=True,final=False,pos=3),
          (10,5):dict(first=False,final=True,pos=3)}
    values={k:scores(4 if k[0]<10 else 3) for k in rows}
    out=compare(rows,values)
    assert [out[k] for k in ("only_first","only_final","same_stage","moved","matched")]==[1]*5
    assert out["first_3"]==1 and out["final_3"]==0 and out["lost_3"]==1
    assert out["min_1_2"]==1 and out["min_1_1"]==0
    assert compare({}, {})["matched"]==0
    with pytest.raises(ValueError):
        compare(rows,{})


def test_transition_counts_add_even_if_nonmonotonic():
    from experiments.loop_continuation.transitions import compare
    rows={(2,0):dict(first=True,final=False,pos=3),(10,0):dict(first=False,final=True,pos=3)}
    s=-np.ones(16)
    s[15]=1.
    t=s.copy()
    t[8]=1.
    t[4]=0.
    out=compare(rows,{(2,0):s,(10,0):t})
    assert out["gained_4"]==out["min_4_1"]==1 and out["gained_3"]==0
