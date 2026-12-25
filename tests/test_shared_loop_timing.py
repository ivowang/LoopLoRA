import pytest

from experiments.shared_loop.timing import align, aggregate


def test_separate_generation_time_and_forward_counts_from_journal():
    marker = dict(binding={"depth":3,"stage":2},scores={"ab":{"count":4,"seconds":4.}},
                  calls={"ab":{"forwards":3}},seconds=5.)
    seq = [dict(event="vllm_generation",depth=3,task="ab",requests=4,generated_tokens=11,prompt_tokens=36,
                seconds=3.,generated_tokens_per_second=11/3),
           dict(event="evaluation",depth=3,task="ab",count=4,seconds=4.),
           dict(event="evaluation_complete",stage=2,seconds=5.)]
    rows = align(seq,marker,["ab"])
    stats = aggregate(rows)
    assert stats["tokens_per_second"]==11/3
    assert stats["emitted_per_forward"]==11/3
    marker["calls"]["ab"]={}
    assert aggregate(align(seq,marker,["ab"]))["emitted_per_forward"] is None
    for i,key,value in ((0,"requests",5),(1,"count",5),(0,"task","bad"),(2,"stage",3)):
        wrong=list(seq)
        wrong[i]=wrong[i]|{key:value}
        with pytest.raises(ValueError):
            align(wrong,marker,["ab"])
    with pytest.raises(ValueError):
        align(seq[1:],marker,["ab"])
