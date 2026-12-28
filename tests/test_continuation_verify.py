import pytest


def test_verify_is_bound_to_exact_file_list_and_bytes(tmp_path):
    from experiments.loop_continuation.verify import compare_tree
    a,b=tmp_path/"a",tmp_path/"b"
    for p in a,b:
        p.mkdir()
        (p/"one.csv").write_bytes(b"content")
    assert set(compare_tree(a,b))=={"one.csv"}
    (b/"one.csv").write_bytes(b"other")
    with pytest.raises(ValueError):
        compare_tree(a,b)
    (b/"one.csv").write_bytes(b"content")
    (b/"extra.csv").write_bytes(b"extra")
    with pytest.raises(ValueError):
        compare_tree(a,b)


def test_independent_actual_loss_audit_distinguishes_recovery_and_strong_flip():
    from test_continuation import mini_panel
    from experiments.loop_continuation.analysis import compact,coverage
    from experiments.loop_continuation.verify import loss_audit
    _,_,i,raw=mini_panel()
    d=compact(i,raw)
    for which in ("first","final"):
        counts=coverage(i,d,which)
        loss_audit(d,which,counts)
        counts["pick_return_c"]+=1
        with pytest.raises(ValueError):
            loss_audit(d,which,counts)


def test_scored_rows_require_group_and_predictor_history_isolation():
    from experiments.loop_continuation.verify import risk_audit
    from experiments.loop_continuation.analysis import compact,build_forecasts
    from test_continuation import mini_panel
    arm,split,i,raw=mini_panel()
    d=compact(i,raw)
    rows=build_forecasts(arm,split,i,d)
    assert len(rows)==2
    risk_audit(d,i,rows)
    with pytest.raises(ValueError):
        risk_audit(d,i,rows[:1])
    rows[0]["nn"]=200.
    with pytest.raises(ValueError):
        risk_audit(d,i,rows)
