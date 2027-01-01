"""Download only known public files and verify the pinned bytes before use."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from ..common import atomic, sha

LOCK = json.loads(Path(__file__).with_name("sources.lock.json").read_bytes())
CHUNK = 512 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid(path, item):
    return path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]


def remote_range(item, interval):
    """Translate a local chunk offset to the inclusive upstream byte span."""
    if interval is None and "byte_range" not in item:
        return None
    lo, hi = interval or (0, item["bytes"] - 1)
    start, end = item.get("byte_range", (0, item["bytes"] - 1))
    full_size = item.get("upstream_bytes", item["bytes"])
    require(0 <= start <= end < full_size and end - start + 1 == item["bytes"], "Bad source extent")
    require(0 <= lo <= hi < item["bytes"], "Requested data outside pinned extent")
    return start + lo, start + hi, full_size


def request(item, interval=None):
    """Retries may use HF main, but the file digest must still match the pin."""
    import requests

    urls = [item["url"]]
    if urls[0].startswith("https://huggingface.co/"):
        urls.append(urls[0].replace(f"/resolve/{item['revision']}/", "/resolve/main/"))
    headers = {"Accept-Encoding": "identity"}
    span = remote_range(item, interval)
    if span:
        lo, hi, full_size = span
        headers["Range"] = f"bytes={lo}-{hi}"
    for attempt in range(6):
        url = urls[attempt % len(urls)]
        try:
            with requests.Session() as client:
                client.trust_env = False  # Do not use local netrc credentials.
                with client.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if span:
                        expected = f"bytes {lo}-{hi}/{full_size}"
                        require(
                            response.status_code == 206 and response.headers.get("Content-Range") == expected,
                            "Unexpected source byte range",
                        )
                        require(len(response.content) == hi - lo + 1, "Truncated byte range")
                    else:
                        require(len(response.content) == item["bytes"], "Unexpected source length")
                    return response.content
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(attempt + 1)


def download(item, dest, workers):
    """Use resumable ranges on large HF artifacts, then check the combined file."""
    parts = []
    with atomic(dest) as staging:
        if item["bytes"] > 2 * CHUNK and item["url"].startswith("https://huggingface.co/"):

            def piece(start):
                end = min(start + CHUNK, item["bytes"]) - 1
                p = dest.with_name(f".{item['sha256']}.{start}.chunk")
                if not p.exists() or p.stat().st_size != end - start + 1:
                    chunk = request(item, (start, end))
                    with atomic(p) as tmp:
                        tmp.write_bytes(chunk)
                return p

            with ThreadPoolExecutor(workers) as pool, staging.open("wb") as out:
                for p in pool.map(piece, range(0, item["bytes"], CHUNK)):
                    out.write(p.read_bytes())
                    parts.append(p)
        else:
            staging.write_bytes(request(item))
        for p in parts:
            p.unlink()
        require(valid(staging, item), f"Source digest mismatch for {dest.name}")


def sources(root, fetch=False, workers=6):
    paths = {}
    for name, item in LOCK.items():
        path = root / item["local_path"]
        if not valid(path, item):
            if not fetch:
                raise ValueError(f"Missing or changed source {path}. Restore it or use --fetch.")
            print(f"Fetching {name}", flush=True)
            download(item, path, workers)
        paths[name] = path
    return paths


def raw(src, name):
    import gzip

    path = src[name]
    fmt = LOCK[name]["format"]
    if fmt == "parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path, use_threads=False).to_pylist()
    require(fmt in {"jsonl", "jsonl.gz"}, "Unsupported format")
    with gzip.open(path, "rb") if fmt == "jsonl.gz" else path.open("rb") as f:
        return [json.loads(line) for line in f if line.strip()]
