"""Keep historical, standalone evidence ZIPs usable after moving the reports to docs."""
import os
from pathlib import Path
import re


def add_documents(files, here, *, paper=False):
    """Install the narrative at the paths referenced by the frozen summary.md in each ZIP."""
    repo = here.parents[1]
    archive = (here/"report").resolve().parent
    module = here.relative_to(repo)
    documents = {module/source.relative_to(archive):source
                 for pattern in ("*.md", "plan/*.md") for source in archive.glob(pattern)}
    if module/"README.md" not in documents:
        raise FileNotFoundError(archive/"README.md")
    if paper:
        # This bundle describes the historical LoopLoRA arm, not today's InfLoRA paper section.
        documents[Path("paper.md")] = archive.parent/"README.md"
    targets = {(repo/name).resolve():name for name in files}
    targets.update({source:name for name,source in documents.items()})
    for name,source in documents.items():
        def link(match):
            href = match[1]
            if "://" in href or href.startswith("#"):
                return match[0]
            path,sep,anchor = href.partition("#")
            destination = (source.parent/path).resolve()
            if destination in targets:
                url = os.path.relpath(targets[destination],name.parent)
            else:
                kind = "tree" if destination.is_dir() else "blob"
                url = f"https://github.com/ivowang/LoopLoRA/{kind}/motivation/{destination.relative_to(repo)}"
            return f"]({url}{sep}{anchor})"

        text = source.read_text(encoding="utf-8")
        files[name] = re.sub(r"\]\(([^)]+)\)",link,text).encode("utf-8")
