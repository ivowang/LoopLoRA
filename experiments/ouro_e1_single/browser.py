"""Exercise every comparison, including within-run answer changes, in offline Chromium."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .protocol import require

TRAVERSE = """() => {
    const seen = new Set();
    let views = 0;
    for (const task of names){
        el("task").value = task;
        for (const option of Array.from(el("mode").options)){
            el("mode").value = option.value;
            el("filter").value = "all";
            select();
            const {q, l, r, m} = view;
            if (q.length !== 256 || selected.length !== 256) throw Error("Question count");
            if (m === "a" && (!l.cell.task_complete_here || !r.cell.task_complete_here))
                throw Error("Wrong task completion");
            if (m.startsWith("g") && (l.g !== +m.slice(1) || r.g !== l.g))
                throw Error("Step mismatch");
            if (["seq","mix"].includes(m) &&
                (l.a !== m || r.a !== m || !l.cell.task_complete_here || r.g !== 1000))
                throw Error("Wrong retention comparison");
            for (const {rows, cell, k} of [l,r]){
                seen.add(k);
                if (rows.length !== 256 || rows.reduce((s,x)=>s+x[1],0)!==cell.correct ||
                    rows.reduce((s,x)=>s+x[2],0)!==cell.format_valid ||
                    rows.reduce((s,x)=>s+x[4],0)!==cell.generated_tokens ||
                    rows.filter(x=>x[3]==="length").length!==cell.length_stops)
                        throw Error("Totals disagree");
            }
            const n = f=>{
                el("filter").value=f;
                filterRows();
                if(!selected.length && (!el("item").hidden || !el("export").disabled))
                    throw Error("Empty filter");
                return selected.length;
            };
            const both=n("both"), left=n("left"), right=n("right"), neither=n("neither");
            if (left+right+both+neither !== 256 || both+left !== l.cell.correct ||
                both+right !== r.cell.correct || n("different")!==left+right)
                    throw Error("Partition error");
            if(n("limit")!==l.rows.filter((x,i)=>x[3]==="length"||r.rows[i][3]==="length").length)
                throw Error("Length filter");
            n("all"); move(255);
            if (!el("qid").textContent.endsWith(q[255][0]) || el("prompt").textContent!==q[255][1] ||
                el("answer").textContent!==q[255][2] ||
                el("output0").textContent!==(l.rows[255][0]||"〔空输出〕") ||
                el("output1").textContent!==(r.rows[255][0]||"〔空输出〕"))
                    throw Error("Displayed row");
            views++;
        }
    }
    return [views,seen.size,seen.size*256];
}"""


def inspect(page, source, pdf, proofs):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(source.resolve().as_uri())
    page.evaluate("() => document.fonts.ready")
    require(not errors, str(errors))
    counts = page.evaluate(TRAVERSE)
    require(counts == [140, 219, 56064], f"Coverage {counts}")
    require(page.locator("article table").count() == 4 and
            page.locator(".mini svg").count() == 10, "Missing chart/table")
    page.select_option("#mode", "a")
    page.select_option("#task", "binary_matrix")
    require(page.evaluate("() => [view.l.g,view.r.g]") == [300, 983], "Task step")
    page.locator("#next").click()
    require(page.locator("#jump").input_value() == "2", "Question advance")
    result = page.evaluate("""() => view.q.map((q,i)=>[q[0],view.l.rows[i][0],view.r.rows[i][0]])""")
    with page.expect_download() as event:
        page.locator("#export").click()
    rows = [json.loads(line) for line in event.value.path().read_text().splitlines()]
    require([[r["id"], r["left"]["prediction"], r["right"]["prediction"]]
             for r in rows] == result, "Exported text differs")
    page.locator("#final a").first.click()
    require(page.evaluate("() => view.t===names[0] && view.m==='g1000'"), "Task link")
    for width in (375, 820, 1050):
        page.set_viewport_size({"width": width, "height": 1080})
        require(page.evaluate("() => document.body.scrollWidth <= document.documentElement.clientWidth"),
                f"Screen width {width}")
    page.emulate_media(media="print")
    layout = page.evaluate("""() => Array.from(document.querySelectorAll("article")).map(a=>{
        const m=a.querySelector("main"), f=a.querySelector("footer");
        return [a.id,Math.floor(f.getBoundingClientRect().top-m.getBoundingClientRect().bottom),
                m.scrollWidth-m.clientWidth];
    })""")
    if proofs:
        proofs.mkdir(parents=True, exist_ok=True)
        for name, *_ in layout:
            page.locator("#"+name).screenshot(path=str(proofs/f"{name}.png"))
    require(len(layout) == 4 and all(room > 8 and spill == 0 for _, room, spill in layout),
            f"Print layout {layout}")
    if pdf:
        page.pdf(path=str(pdf), format="A4", prefer_css_page_size=True, print_background=True,
                 outline=True)
    require(not errors, str(errors))
    return dict(views=counts[0], cells=counts[1], records=counts[2], layout=layout)


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--pdf", type=Path)
    cli.add_argument("--proofs", type=Path)
    cli.add_argument("--browser")
    args = cli.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=args.browser,
                                     args=["--disable-gpu", "--disable-dev-shm-usage"])
        page = browser.new_page(offline=True, accept_downloads=True)
        print(json.dumps(inspect(page, args.source, args.pdf, args.proofs)))
        browser.close()
