"""The curated motivation index must still reach every published report after a rebuild."""
import re
from urllib.parse import unquote, urlsplit

from .protocol import GRID, REPO, TAGS
from .report import REPORT
from .scope import TRACK, budgets


def test_motivation_entry_points():
    home = (REPORT/"README.md").read_text()
    for parent in (REPO/"README.md", REPO/"docs/README.md"):
        assert "motivation/README.md" in parent.read_text()
    for tag in TAGS:
        page = f"exposure/{tag}"
        assert f"({page}/README.md#串行-inflora)" in home
        assert (f"({page}/README.md#串行原始-lora)" in home)==(tag==TRACK)
        for n in GRID:
            point = f"{n//1000}k"
            assert f"({page}/immediate.md#总暴露量-{point})" in home
            link = f"(task-count/{tag}/{point}.md)"
            assert (link in home)==(n in budgets(tag))
    assert {p.name for p in (REPORT/"task-count").iterdir() if p.is_dir()}=={TRACK}
    assert not any(REPORT.rglob("*.py"))
    assert not (REPO/"experiments/inflora_scaling/report").exists()


def check_embeds(page,charts):
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)",page)
    assert images==[path+".png" for path in charts]
    for path in charts:
        assert f"({path}.pdf)" in page and f"({path}.svg)" in page


def test_exposure_page_expands_each_mean_in_place():
    page = (REPORT/"exposure/README.md").read_text()
    suites = [(TRACK,"plain")]+[(tag,"inflora") for bench in ("crg","trace")
                                for tag in TAGS if tag.endswith("-"+bench)]
    check_embeds(page,[f"../figures/{tag}/{view}-{method}"
                       for tag,method in suites for view in ("mean","tasks")])


def test_task_count_page_expands_every_budget_under_its_group():
    page = (REPORT/"task-count/README.md").read_text()
    charts = ["prefix-extra","prefix-tasks-4k","prefix-tasks-16k","prefix-tasks-64k",
              "prefix","prefix-tasks-128k","prefix-tasks-256k"]
    check_embeds(page,[f"../figures/{TRACK}/{name}" for name in charts])
    for n in budgets(TRACK):
        assert f"(#{n//1000}k)" in page and f"({TRACK}/{n//1000}k.md#逐任务矩阵)" in page


def test_local_navigation():
    # Only follow Markdown links inside this study. Check external repository targets
    # for existence, without pulling other branches' experiments into our index.
    paths = {p for p in REPORT.rglob("*.md")}
    pending = [REPORT/"README.md"]
    visited = set()
    while pending:
        page = pending.pop()
        if page in visited:
            continue
        visited.add(page)
        for ref in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
            url = urlsplit(ref)
            if url.scheme or url.netloc:
                continue
            target = (page.parent/unquote(url.path)).resolve() if url.path else page
            assert target.exists() and target.is_relative_to(REPO), (page,ref)
            if target.is_dir():
                target = target/"README.md"
            if target in paths:
                pending.append(target)
            if target.suffix==".md" and url.fragment:
                headings = re.findall(r"^#+ (.*)$", target.read_text(), re.MULTILINE)
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert unquote(url.fragment) in slugs, (page,ref)
    assert visited==paths, sorted(paths-visited)


def test_archived_reports_still_resolve():
    for folder in ("ouro_crg_full_sft","ouro_crg_full_sft/extension","ouro_e1_order","ouro_e1_single",
                   "ouro_peft_order","ouro_peft_scaling","peft_replication"):
        package = REPO/"experiments"/folder
        assert not any(package.glob("*.md"))
        target = (package/"report").resolve(strict=True)
        assert target.is_dir() and target.is_relative_to(REPORT/"archive")
