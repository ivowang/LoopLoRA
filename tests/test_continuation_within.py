import math

import numpy as np
import pytest


def row(s,y,base,on,i=1,k=2,fold=-1,status="ok"):
    return dict(arm="lora-adam",split="dev",group=s,y=y,i=i,k=k,fold=fold,status=status,
                p_base=base,p_on=on)


def test_within_only_compares_the_same_cell_and_out_of_sample_fold():
    from experiments.loop_continuation.within import pairs
    a=[row("a",1,.75,.25),row("b",0,.25,.75),row("a",0,.1,.9),
       row("c",0,.3,.7,k=3),row("d",0,.4,.6,fold=2),row("e",0,.6,.5,i=2),
       row("f",0,"","",status="dev_overlap"),row("g",1,.3,.9,k=4)]
    record=pairs(a)
    assert record.info["unmatched"]==1 and record.info["matched"]==1
    assert record.info["pairs"]==1
    np.testing.assert_allclose(record.score(),[1.,0.,-math.log(.9),-math.log(.1)])
    assert record.summary(30)["status"]=="sparse" and record.summary(30)["rank_on"] is None


def test_event_equal_not_pair_equal_with_repeated_and_absent_controls():
    from experiments.loop_continuation.within import pairs
    a=[row("a",1,.7,.5),row("b",0,.1,.5),row("c",0,.2,.5),
       row("d",1,.3,.2,k=3),row("e",0,.6,.2,k=3)]
    rec=pairs(a)
    assert rec.info["pairs"]==3 and rec.info["matched"]==2
    r=rec.score()
    np.testing.assert_allclose(r[[0,1,3]],[.5,.5,math.log(2)])
    assert rec.score([3,1,2,1,1])[0]==pytest.approx(.75)
    assert rec.score([.3,.1,.2,.1,.1])[0]==pytest.approx(.75)
    assert rec.score([1,0,0,1,1])[0]==pytest.approx(0)
    assert rec.score([0,1,2,1,0]) is None


def test_conditional_score_invariant_to_common_logit_shifts_and_group_draws():
    from experiments.loop_continuation.within import pairs
    def shift(u,c):
        return u*c/(1-u+c*u)
    a=[row(str(n),n%2,u,shift(u,10 if n%3 else .2),k=2+n%3)
       for n,u in enumerate(np.linspace(.02,.89,24))]
    rec=pairs(a)
    x=rec.summary(120)
    assert x==rec.summary(120)
    assert x["draws"]==120 and x["status"]=="ok"
    assert abs(x["dll"])<1e-12 and abs(x["drank"])<1e-12
    assert abs(x["dll_hi"])<1e-12 and abs(x["dll_lo"])<1e-12
    with pytest.raises(ValueError):
        pairs([row("a",1,0.,.2),row("b",0,.5,.6)])


def test_reverse_intervention_retains_pairs_and_has_distinct_outputs():
    from experiments.loop_continuation.within import compare
    pairs=[dict(row(str(i),i%2,.5,.1 if i%2 else .9),p_no=.9 if i%2 else .1)
           for i in range(12)]
    a=compare(pairs)[0]
    b=compare(pairs,"no")[0]
    assert a["pairs"]==b["pairs"]==36 and a["matched"]==b["matched"]==6
    assert a["rank_on"]==0 and b["rank_no"]==1 and b["drank"]==.5
    assert "rank_on" not in b and b["dll"]>0 and a["dll"]<0
