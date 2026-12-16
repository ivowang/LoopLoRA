"""Check a standalone E1 HTML report in offline Chromium and optionally print it."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .protocol import require


# Traverse the user-facing selectors. Count unique records through task IDs,
# rather than assuming 140 pairings represent 280 independent prediction sets.
TRAVERSE = """() => {
    const seen = new Set();
    let views = 0;
    for (const t of tasks) {
        $("task").value=t;
        for (const opt of Array.from($("point").options)) {
            $("point").value=opt.value;
            $("filter").value="all";
            ix=0;
            setView();
            const {gs,gm,s,m,q,a,b}=view;
            if(q.length!==256 || a.length!==256 || b.length!==256) throw Error("Record count");
            if(view.byTask && (s.task_epoch_end!==String(view.n) || m.task_epoch_end!==String(view.n)))
                throw Error("Incorrect task-local step");
            if(!view.byTask && (gs!==view.n || gm!==view.n)) throw Error("Incorrect global step");
            for (const [arm,step,cell,rows] of [["seq",gs,s,a],["mix",gm,m,b]]) {
                seen.add(key(arm,step,t));
                if(rows.reduce((n,r)=>n+Number(r[1]),0)!==cell.correct) throw Error("Correct count");
                if(rows.reduce((n,r)=>n+Number(r[2]),0)!==cell.format_valid) throw Error("Valid count");
                if(rows.filter(r=>r[3]==="length").length!==cell.length_stops) throw Error("Length count");
                if(rows.reduce((n,r)=>n+r[4],0)!==cell.generated_tokens) throw Error("Generated tokens");
            }
            const n=filter=>{$("filter").value=filter; findRows(); return matched.length;};
            const both=n("both"),onlyS=n("seq"),onlyM=n("mix"),neither=n("neither");
            if(both+onlyS!==s.correct || both+onlyM!==m.correct ||
               both+onlyS+onlyM+neither!==256) throw Error("Filter partition");
            n("all"); moveTo(256);
            if($("qid").textContent!==q[255][0] || $("prompt").textContent!==q[255][1] ||
               $("seq-text").textContent!==(a[255][0]||"〔空输出〕") ||
               $("mix-text").textContent!==(b[255][0]||"〔空输出〕")) throw Error("Displayed text");
            views++;
        }
    }
    $("task").value=tasks[0]; $("point").value="g3000"; ix=0; setView();
    return [views,seen.size,seen.size*256];
}"""


def inspect(page, source, pdf, proofs):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(source.resolve().as_uri())
    page.evaluate("() => document.fonts.ready")
    require(not errors, errors)
    views = page.evaluate(TRAVERSE)
    require(views == [140, 259, 66304], f"Coverage: {views}")
    require(page.locator("article table").count() == 4 and
            page.locator("article svg.plot").count() == 12, "Missing chart or table")
    for width in (375, 1050):
        page.set_viewport_size({"width": width, "height": 1000})
        require(page.evaluate("() => document.body.scrollWidth <= document.documentElement.clientWidth"),
                f"Horizontal page overflow: {width}")
    page.select_option("#point", "l3")
    page.select_option("#task", "binary_matrix")
    require(page.evaluate("() => [view.gs,view.gm]") == [900, 2992], "Wrong last training point")
    page.fill("#search", "E1_no_matching_question_983271049")
    require(page.locator("#empty").is_visible() and not page.locator("#qa").is_visible(),
            "An empty search displayed a stale answer")
    page.fill("#search", "")
    page.locator("#next").click()
    require(page.locator("#index").input_value() == "2", "Question navigation")
    with page.expect_download() as event:
        page.locator("#downloads button").last.click()
    file = event.value.path()
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == 256 and all(r["task"] == "binary_matrix" and
            (r["seq"]["step"], r["mix"]["step"]) == (900, 2992) for r in rows), "JSONL download")
    require(rows[1]["id"] == page.locator("#qid").inner_text(), "Exported wrong question")
    page.emulate_media(media="print")
    layout = page.evaluate("""() => Array.from(document.querySelectorAll("article")).map(a=>{
        const m=a.querySelector("main"), f=a.querySelector("footer");
        return [a.id,Math.round(f.getBoundingClientRect().top-m.getBoundingClientRect().bottom),
                m.scrollWidth-m.clientWidth];
    })""")
    require(len(layout) == 5 and all(space > 8 and overflow == 0 for _, space, overflow in layout),
            f"Page layout: {layout}")
    if pdf:
        page.pdf(path=str(pdf), format="A4", prefer_css_page_size=True, print_background=True,
                 outline=True)
    if proofs:
        proofs.mkdir(parents=True, exist_ok=True)
        for name, *_ in layout:
            page.locator("#"+name).screenshot(path=str(proofs/f"{name}.png"))
    require(not errors, errors)
    return dict(views=views[0], cells=views[1], predictions=views[2], print_layout=layout)


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--pdf", type=Path)
    cli.add_argument("--proofs", type=Path)
    cli.add_argument("--browser", help="Path to a Chromium executable")
    args = cli.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=args.browser,
                                             args=["--disable-gpu", "--disable-dev-shm-usage"])
        pg = browser.new_page(offline=True, accept_downloads=True)
        print(json.dumps(inspect(pg, args.source, args.pdf, args.proofs)))
        browser.close()
