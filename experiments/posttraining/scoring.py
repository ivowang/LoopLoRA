"""Use the same binary verifier for the demonstrations, RL and development curves."""

from concurrent.futures import ThreadPoolExecutor

from .decode import answer


def grade(text, row):
    domain, truth = row["domain"], row["truth"]
    if domain == "math":
        from .math_judge import evaluate

        return evaluate(text, truth)
    if domain == "code":
        from .code_judge import verdict

        status = verdict(text, truth)
        if status == "invalid_truth":
            raise ValueError("Invalid code test")
        return {"score": status == "pass", "status": status}
    if domain == "if":
        from .instructions import evaluate, official

        if row.get("suite") in {"ifeval", "ifbench"}:
            result = official(text, truth, row["suite"])
        else:
            result = evaluate(text, truth)
        if result["status"] in {"timeout", "checker_error", "invalid_truth"}:
            raise RuntimeError(f"Instruction verification failed on {row['uid']}: {result['status']}")
        return result
    raise ValueError(domain)


def score(rows, outputs, tok, group=1):
    """Parallelize isolated candidate runtimes, keep symbolic checks on main thread."""
    with ThreadPoolExecutor(10) as pool:
        todo = []
        for i, (row, out) in enumerate(
            zip((r for r in rows for _ in range(group)), outputs, strict=True)
        ):
            text = answer(tok, out["ids"])
            out.update(uid=row["uid"], sample=i % group, empty=not text.strip())
            if row["domain"] == "code":
                todo.append((out, pool.submit(grade, text, row)))
            else:
                out.update(grade(text, row))
        for out, job in todo:
            out.update(job.result())
    return outputs
