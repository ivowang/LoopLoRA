"""Fetch fixed parquet row groups from the upstream unfiltered Dolci candidate pool."""

from concurrent.futures import ThreadPoolExecutor
import io
import re
import tempfile
import time

import pyarrow.parquet as pq
import requests

from .common import atomic, data_root

REV = "c84f92b92e6e9b7ea177c49e6b01107d27c5b314"
REPO = "allenai/Dolci-Think-RL-7B-Completions-DPO"
FILES = {
    "math": ("math", 6, [(4, 4), (0, 4), (3, 4), (5, 4)]),
    "code": ("coding", 9, [(0, 0), (8, 4), (4, 4), (1, 4)]),
    "if": ("if", 4, [(1, 4), (3, 4), (0, 4), (2, 4), (0, 0)]),
}


def fetch(url, region):
    for iteration in range(6):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={region}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(15, 60),
            ) as response:
                if response.status_code != 206:
                    raise ValueError("Host did not return a range")
                a, b, size = map(
                    int,
                    re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"]).groups(),
                )
                u, v = region.split("-")
                expected = (int(u), int(v)) if u else (size - int(v), size - 1)
                if (a, b) != expected or len(response.content) != b - a + 1:
                    raise ValueError("Incorrect partial response")
                return response.content
        except (requests.RequestException, ValueError):
            if iteration == 5:
                raise
            time.sleep(iteration + 1)


def files(domain):
    name, count, pieces = FILES[domain]
    for part, group in pieces:
        url = (
            f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
            f"data/{name}-{part:05d}-of-{count:05d}.parquet"
        )
        yield data_root() / "raw" / f"{name}-{part}-{group}.parquet", url, group


def download(path, url, group):
    tail = fetch(url, "-131072")
    size = int.from_bytes(tail[-8:-4], "little") + 8
    if size > len(tail):
        tail = fetch(url, f"-{size}")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-size:]))
    g = meta.row_group(group)
    intervals = []
    for i in range(g.num_columns):
        c = g.column(i)
        start = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        intervals.append((start, start + c.total_compressed_size))
    low = min(x for x, _ in intervals)
    high = max(x for _, x in intervals)
    width = 512 * 1024

    def read(a):
        return a, fetch(url, f"{a}-{min(a + width, high) - 1}")

    with tempfile.NamedTemporaryFile(dir=path.parent) as h, ThreadPoolExecutor(16) as pool:
        h.write(b"PAR1")
        for offset, content in pool.map(read, range(low, high, width)):
            h.seek(offset)
            h.write(content)
        h.write(tail)
        h.flush()
        table = pq.ParquetFile(h.name, pre_buffer=False).read_row_group(group)
        with atomic(path) as out:
            pq.write_table(table, out, compression="zstd")


if __name__ == "__main__":
    (data_root() / "raw").mkdir(parents=True, exist_ok=True)
    for domain in FILES:
        for path, url, group in files(domain):
            if not path.exists():
                download(path, url, group)
            print(path.name, pq.read_metadata(path).num_rows, flush=True)
