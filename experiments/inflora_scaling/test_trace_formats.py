"""Keep strict TRACE accuracy separate from the suffix/prefix whitespace diagnostic."""
from .trace_formats import inspect, sources


def test_first_letter_versus_exact_match():
    items = [" A. response", "\nB", "C.", "  ", ""]
    dev = [{"target":x} for x in ("A", "B", "C", "D", "E")]
    s = inspect("ScienceQA",items,dev)
    assert (s["first_space"],s["first_lf"],s["leading"])==(2,1,3)
    assert s["raw_correct"]==1 and s["trimmed_correct"]==3 and s["gained"]==2 and s["lost"]==0
    n = inspect("NumGLUE-cm",items,dev)
    assert n["raw_correct"]==0 and n["trimmed_correct"]==1
    assert items==[" A. response", "\nB", "C.", "  ", ""]


def test_format_paths():
    for tag in ("ouro-trace","inkling-trace"):
        a,b = sources(tag,128000,2,2293)
        c,d = sources(tag,256000,2,4583)
        assert a[0]==c[0] and a[1]!=c[1] and b[0]!=d[0]
        assert a[1].endswith("02/eval/002293") and b[1].endswith("128000/eval/002293")
        mixed,serial = sources(tag,128000,8,8092)
        assert mixed[1]==f"eval/{tag}/mixed/128000"
        assert serial[0]==b[0] and serial[1]!=b[1]
