"""Test the downloaded HTML completely offline, then export the print layout."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .protocol import require

TRAVERSE = r"""() => {
    const w = window.inspector, D = w.D, $ = id => document.getElementById(id);
    const seen = new Set();
    let views = 0;
    for (const t of D.taskNames) {
        $('task').value=t;
        for (const opt of $('point').options) {
            $('point').value=opt.value;
            for(const group of ['all','1','3']){
                $('group').value=group;
                const checkFilter=mode=>{
                    $('filter').value=mode;
                    w.current();
                    return new Set(w.indices);
                };
                const all=checkFilter('all');
                if (group==='1' && ['e2','e3'].includes(opt.value)){
                    if(w.selected.length || all.size || !$('detail').hidden) throw Error('Empty group');
                    continue;
                }
                const expected=opt.value==='g0'?1:(group==='all'&&!['e2','e3'].includes(opt.value)?6:3);
                if(w.selected.length!==expected || all.size!==256)throw Error('Missing arms');
                const yes=checkFilter('correct'),no=checkFilter('wrong'),mixed=checkFilter('split');
                if(yes.size+no.size+mixed.size!==256 ||
                    new Set([...yes,...no,...mixed]).size!==256)throw Error('Filter partition');
                for(let i=0; i<256;i++){
                    const correct=w.selected.filter(s=>s.records[i][1]).length;
                    if(yes.has(i)!==(correct===expected) || no.has(i)!==(correct===0))
                        throw Error('Filter contents');
                }
                checkFilter('all');w.move(255);
                if($('question').textContent!==D.q[t][255][1] || $('target').textContent!==D.q[t][255][2])
                    throw Error('Question alignment');
                const rendered=Array.from(document.querySelectorAll('#answers article pre'));
                for(const [i,s] of w.selected.entries()){
                    const r=s.meta, n=+s.a[1];
                    if(r.task!==t || s.records.length!==256) throw Error('Wrong task');
                    if(s.a!=='base'){
                        if(group!=='all' && group!==s.a[1])throw Error('Group selection');
                        if(opt.value[0]==='g' && r.step!==Number(opt.value.slice(1))*n*100)
                            throw Error('Wrong grid time');
                        if(opt.value[0]==='e' && r.completed_epoch!==+opt.value[1])
                            throw Error('Wrong local time');
                        if(opt.value==='a' && (r.local_updates!==100*n || r.completed_epoch!==n))throw Error('Wrong last step');
                    }
                    if(s.records.filter(x=>x[1]).length!==r.correct ||
                       s.records.filter(x=>x[2]).length!==r.format_valid ||
                       s.records.filter(x=>x[3]==='length').length!==r.length_stops ||
                       s.records.reduce((n,x)=>n+x[4],0)!==r.generated_tokens)throw Error('Count mismatch');
                    if(rendered[i].textContent!==(s.records[255][0]||'〔空输出〕'))throw Error('Wrong text');
                    seen.add(s.key);
                }
                views++;
            }
        }
    }
    $('group').value='all';$('task').value=D.taskNames[0];$('point').value='g10';w.current();
    return [views,seen.size,seen.size*256];
}"""

LAYOUT = """() => Array.from(document.querySelectorAll('.sheet:not(.screen)')).map(s=>{
    const f=s.querySelector('footer'),content=f.previousElementSibling;
    const width=Math.max(...Array.from(s.querySelectorAll('.scroll')).map(t=>t.scrollWidth-t.clientWidth));
    return [s.id,Math.round(f.getBoundingClientRect().top-content.getBoundingClientRect().bottom),width];
})"""


def inspect(page, path, pdf, proofs):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(path.resolve().as_uri())
    page.evaluate("() => document.fonts.ready")
    require(not errors, errors)
    require(page.locator("svg").count() == 2 and page.locator("table").count() == 9, "Charts/tables missing")
    result = page.evaluate(TRAVERSE)
    require(result == [430, 688, 176128], result)
    for width in (375, 1120):
        page.set_viewport_size({"width": width, "height": 1200})
        require(page.evaluate("() => document.body.scrollWidth <= document.documentElement.clientWidth"),
                f"Horizontal document overflow {width}")
    page.select_option("#task", "binary_matrix")
    page.select_option("#point", "a")
    steps = page.evaluate("() => inspector.selected.map(s=>s.meta.step)")
    require(steps == [300, 300, 983, 900, 900, 2992], f"Display time mismatch {steps}")
    page.locator("#next").click()
    require(page.locator("#number").input_value() == "2", "Next answer")
    page.locator("#prev").click()
    require(page.locator("#number").input_value() == "1", "Previous answer")
    if proofs:
        proofs.mkdir(parents=True, exist_ok=True)
        page.locator("#examples").screenshot(path=str(proofs/"examples.png"))
    page.emulate_media(media="print")
    layout = page.evaluate(LAYOUT)
    if proofs:
        for name, *_ in layout:
            page.locator("#"+name).screenshot(path=str(proofs/f"{name}.png"))
    require(len(layout) == 4 and all(g > 8 and w == 0 for _, g, w in layout), f"Print layout {layout}")
    if pdf:
        page.pdf(path=str(pdf), format="A4", prefer_css_page_size=True, print_background=True,
                 outline=True)
    require(not errors, errors)
    return dict(views=result[0], cells=result[1], predictions=result[2], layout=layout)


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    cli = ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("--pdf", type=Path)
    cli.add_argument("--proofs", type=Path)
    cli.add_argument("--browser")
    args = cli.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=args.browser,
                                             args=["--disable-gpu", "--disable-dev-shm-usage"])
        try:
            print(json.dumps(inspect(browser.new_page(offline=True), args.source, args.pdf, args.proofs)))
        finally:
            browser.close()
