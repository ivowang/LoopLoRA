"""Report fixtures with known paired outcomes, including exact ties and zero scores."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .budget import csv_file
from .viewer import html
from .protocol import CL, GRID, MIX, TASKS, jobs
from .report import export, fmt, read_series, tables


def fixture():
    cells, records = {}, {}
    for a, b, _ in jobs():
        for i, t in enumerate(TASKS):
            # Use known sets, including one task with a shared zero.
            # Distinct values across the ten budgets expose dropped or transposed columns.
            n = 0 if i == 0 else i*16 + GRID.index(b)*(i+1) + int(a != MIX)
            rows = [dict(id=str(j), correct=(j < n if a == MIX else j >= 256-n)) for j in range(256)]
            cells[a, b, t] = dict(count=256, correct=n, score=n/256, format_valid=256,
                                  length_stops=0, generated_tokens=256)
            records[a, b, t] = rows
    return cells, records


class Report(TestCase):
    def test_exact_and_paired(self):
        data = tables([dict(examples=1000)], [dict(task="dummy")], *fixture())
        self.assertEqual([len(data[n]) for n in ("scores", "series", "comparison")], [200, 20, 110])
        for r in data["comparison"]:
            self.assertEqual(r["cl_only"]+r["mixed_only"]+r["both"]+r["neither"], r["count"])
            delta = 9 if r["task"] == "mean" else int(r["task"] != TASKS[0])
            self.assertEqual(r["cl_minus_mixed_pp"], 100*delta/r["count"])
        self.assertEqual(fmt(15.625), "15.63")

    def test_missing_or_mispaired(self):
        s, a = fixture()
        a[CL[1000], 1000, TASKS[2]].reverse()
        with self.assertRaisesRegex(ValueError, "Different dev examples"):
            tables([], [], s, a)
        s.pop((MIX, 8000, TASKS[0]))
        with self.assertRaisesRegex(ValueError, "Expected exactly"):
            tables([], [], s, a)

    def test_figure_input(self):
        data = tables([dict(examples=1000)], [dict(task="dummy")], *fixture())
        with TemporaryDirectory() as folder:
            path = Path(folder)
            export(path, data)
            loaded = read_series(path)
            self.assertEqual(loaded["cl"][GRID[0]][TASKS[1]], 100*17/256)
            self.assertEqual(loaded[MIX][256000][TASKS[9]], 100*224/256)
            self.assertEqual(loaded["cl"][512000][TASKS[9]], 100*235/256)
            data["series"][-1]["correct"] += 1
            export(path, data)
            with self.assertRaisesRegex(ValueError, "Malformed series"):
                read_series(path)
            data["series"].pop()
            csv_file(path/"series.csv", data["series"])
            with self.assertRaisesRegex(ValueError, "Missing plot point"):
                read_series(path)

    def test_rejects_inconsistent_download(self):
        data = tables([dict(examples=1000)], [dict(task="dummy")], *fixture())
        with TemporaryDirectory() as folder:
            path = Path(folder)
            export(path, data)
            self.assertNotIn("@@DATA@@", html(path))
            data["scores"][0]["correct"] += 1
            csv_file(path/"scores.csv", data["scores"])
            with self.assertRaisesRegex(ValueError, "CSV and figure disagree"):
                html(path)
