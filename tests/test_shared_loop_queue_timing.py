from datetime import datetime, timedelta, timezone

import pytest

from experiments.shared_loop import queue_timing as q


def schedule(records):
    origin = datetime(2026, 12, 24, tzinfo=timezone.utc)
    return [f"{(origin+timedelta(seconds=t)).isoformat()} {event}" for t, event in records]


RUN = [(0, "release signed"),
       (0, "start 1 inkling-trace-lag-train 123"),
       (10, "finish 1 inkling-trace-lag-train 0"),
       (13, "all-audits-verified signed"),
       (14, "start 0 ouro-crg-lag-inflora-evaluate-1-5 125"),
       (19, "finish 0 ouro-crg-lag-inflora-evaluate-1-5 0"),
       (20, "complete formal ['lag']")]


def test_lease_time_does_not_count_any_unassigned_time_as_an_active_process():
    jobs, total, split = q.parse(schedule(RUN), "signed")
    assert (total, split) == (20, 13)
    assert jobs[-1]["start"] == 14 and jobs[-1]["arm"] == "lag-inflora"
    spans = q.summary(jobs, total, split)
    assert spans[0]["unassigned"] == 52-10
    assert spans[1]["unassigned"] == 28-5
    assert spans[-1]["unassigned"] == 80-15
    assert spans[-1]["assigned_pct"] == pytest.approx(18.75)


@pytest.mark.parametrize("index,record", [
    (2, (10, "finish 1 inkling-trace-lag-train 1")),
    (1, (0, "start 4 inkling-trace-lag-train 123")),
    (3, (13, "all-audits-verified other")),
    (4, (12, "start 0 ouro-crg-lag-inflora-evaluate-1-5 125")),
    (5, (19, "finish 0 ouro-crg-lag-evaluate-1-5 0")),
    (6, (20, "complete rollback 2")),
])
def test_no_failing_device_or_wrong_transition_in_the_log(index, record):
    events = list(RUN)
    events[index] = record
    with pytest.raises(ValueError):
        q.parse(schedule(events), "signed")
