"""One-shot isolated Python worker. Only launch via code_judge._run."""

import __future__

import ctypes as c
import hashlib
import io
import json
import marshal
import math
import os
import random
import resource
import sys

_isolated = False


class _Comparison(c.Structure):
    _fields_ = [
        ("index", c.c_uint),
        ("op", c.c_uint),
        ("value", c.c_uint64),
        ("other", c.c_uint64),
    ]


def _check(status):
    if status != 0:
        raise RuntimeError("worker isolation failed")


def _output_limit(profile):
    return (8 if profile == "livecodebench" else 4) * 2**20


def _lockdown(jail, profile):
    global _isolated
    # Dynamic imports require file access. Load supported libraries up front.
    for module in (
        "_socket _strptime urllib.parse array bisect calendar cmath collections.abc copy dataclasses datetime "
        "decimal fractions functools hashlib heapq itertools math operator queue random "
        "re statistics string struct time typing"
    ).split():
        __import__(module)
    random.seed(101)
    libc = c.CDLL(None)
    sec = c.CDLL("libseccomp.so.2")
    sec.seccomp_init.argtypes = [c.c_uint32]
    sec.seccomp_init.restype = c.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    sec.seccomp_rule_add_array.argtypes = [
        c.c_void_p,
        c.c_uint32,
        c.c_int,
        c.c_uint,
        c.POINTER(_Comparison),
    ]
    sec.seccomp_load.argtypes = [c.c_void_p]
    ctx = sec.seccomp_init(0x80000000)  # SCMP_ACT_KILL_PROCESS
    if not ctx:
        raise RuntimeError("libseccomp initialization failed")

    def allow(name, *constraints):
        nr = sec.seccomp_syscall_resolve_name(name.encode())
        if nr < 0:
            raise RuntimeError("unsupported syscall")
        # All comparisons use SCMP_CMP_EQ.
        args = (_Comparison * len(constraints))(
            *(_Comparison(i, 4, value, 0) for i, value in constraints)
        )
        _check(sec.seccomp_rule_add_array(ctx, 0x7FFF0000, nr, len(args), args))

    for name in ("exit", "exit_group", "brk", "munmap", "mremap", "clock_gettime"):
        allow(name)
    allow("read", (0, 0))
    allow("write", (0, 1))
    # Only read/write private anonymous memory. No executable or file mappings.
    allow("mmap", (2, 3), (3, 0x22))

    os.environ.clear()
    os.close(2)
    os.chroot(jail)
    os.chdir("/")
    os.setgroups([])
    os.setresgid(65534, 65534, 65534)
    os.setresuid(65534, 65534, 65534)
    if os.getresuid() != (65534,) * 3 or os.getresgid() != (65534,) * 3 or os.getgroups():
        raise RuntimeError("failed to drop privileges")
    for key, ceiling in (
        (resource.RLIMIT_AS, (1536 if profile == "large_digest" else 256) * 2**20),
        (resource.RLIMIT_CPU, 30 if profile else 2),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, _output_limit(profile)),
        (resource.RLIMIT_NOFILE, 2),
        (resource.RLIMIT_NPROC, 0),
    ):
        limit = resource.getrlimit(key)[1]
        if limit != resource.RLIM_INFINITY:
            ceiling = min(ceiling, limit)
        resource.setrlimit(key, (ceiling, ceiling))
    _check(libc.prctl(4, 0, 0, 0, 0))  # PR_SET_DUMPABLE
    _check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    _check(sec.seccomp_load(ctx))
    _isolated = True


def pack(value, *, for_input=False):
    """Lossless JSON for ordinary Python results, with deterministic map/set order."""
    if type(value) is float and math.isinf(value):
        return {"infinity": 1 if value > 0 else -1}
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, list):
        return [pack(v, for_input=for_input) for v in value]
    if isinstance(value, tuple):
        return {"tuple": [pack(v, for_input=for_input) for v in value]}
    if isinstance(value, dict):
        items = [[pack(k), pack(v, for_input=for_input)] for k, v in value.items()]
        return {"dict": items if for_input else sorted(items, key=lambda item: json.dumps(item[0]))}
    if isinstance(value, (set, frozenset)):
        return {"set": sorted(map(pack, value), key=json.dumps)}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    raise ValueError("unsupported Python value")


def _unpack(value):
    if isinstance(value, list):
        return [_unpack(v) for v in value]
    if isinstance(value, dict):
        if "infinity" in value:
            return value["infinity"] * math.inf
        if "dict" in value:
            return {_unpack(k): _unpack(v) for k, v in value["dict"]}
        if "tuple" in value:
            return tuple(_unpack(v) for v in value["tuple"])
        if "complex" in value:
            return complex(*value["complex"])
        return set(_unpack(v) for v in value["set"])
    return value


def _redirect(text):
    sys.stdin = io.TextIOWrapper(io.BytesIO(text.encode()), encoding="utf8")
    output = io.BytesIO()
    sys.stdout = io.TextIOWrapper(output, encoding="utf8", write_through=True)
    sys.stderr = io.StringIO()
    return output


def _encode_result(value, comparison):
    if comparison in ("digest", "large_digest"):
        # Hash large native lists a chunk at a time. Both executions use the
        # same interpreter and format 2 (no shared-object backreferences).
        # Marshalled bytes never leave this worker and are never deserialized.
        digest = hashlib.sha256()
        if type(value) is list:
            digest.update(b"list")
            for offset in range(0, len(value), 1024):
                digest.update(marshal.dumps(value[offset : offset + 1024], 2))
        else:
            digest.update(b"value")
            digest.update(marshal.dumps(value, 2))
        return digest.hexdigest()
    if comparison == "set":
        value = set(value)
    if comparison == "nonnull" and type(value) is not bool:
        value = value is not None
    return pack(value)


def _execute(code, inputs, function, comparison=None):
    if not _isolated:
        raise RuntimeError("worker isolation is required")
    # LeetCode starters may contain type hints like List[int] without imports.
    flags = __future__.annotations.compiler_flag if comparison == "livecodebench" else 0
    program = compile(code, "<answer>", "exec", flags=flags)
    if function:
        _redirect("")
        namespace = {"__name__": "candidate"}
        exec(program, namespace)
        func = namespace.get(function)
        outputs = []
        for args, kwargs in inputs:
            target = func if func is not None else getattr(namespace["Solution"](), function)
            result = target(*_unpack(args), **_unpack(kwargs))
            outputs.append(_encode_result(result, comparison))
            del result
        return outputs
    outputs = []
    for text in inputs:
        output = _redirect(text)
        try:
            exec(program, {"__name__": "__main__"})
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        result = output.getvalue().decode()
        if comparison == "livecodebench":
            result = hashlib.sha256(result.strip().encode()).hexdigest()
        outputs.append(result)
    return outputs


if __name__ == "__main__":
    # Never read the answer before the OS enforces every restriction.
    profile = sys.argv[2] if len(sys.argv) > 2 else None
    _lockdown(sys.argv[1], profile)
    os.write(1, b"!")
    try:
        request = b"".join(iter(lambda: os.read(0, 65536), b""))
        args = json.loads(request)
        del request
        results = _execute(*args)
        raw = json.dumps(results, allow_nan=False).encode()
        if len(raw) >= _output_limit(profile) or os.write(1, raw) != len(raw):
            os._exit(1)
    except BaseException:
        os._exit(1)
    os._exit(0)
