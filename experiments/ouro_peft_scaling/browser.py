"""Check exact SVG coordinates and all linked table states in an offline Chromium tab."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import GRID, TASKS, require


TEST = """() => {
 const must=(ok,s)=>{if(!ok)throw Error(s)};
 const check=(node,t,i)=>{
   const values=D.hits.map(m=>t<0?m.reduce((n,v)=>n+v[i],0):m[t][i]);
   const n=t<0?2560:256, text=[...node.cells].map(c=>c.textContent);
   for(let m=0;m<2;m++)must(text[1+m]===(values[m]*100/n).toFixed(2)+'%('+values[m]+')','table');
   const d=values[1]-values[0], s=d<0?'−':d>0?'+':'';
   must(text[3]===s+(Math.abs(d)*100/n).toFixed(2),'delta');
 };
 let points=0,states=0;
 for(const [p,svg] of panels.entries()){
   const lines=svg.querySelectorAll('.trace');
   must(lines.length===10,'number of traces');
   for(const g of lines){
     const t=+g.dataset.task,pts=g.querySelector('polyline').points;
     must(pts.length===D.grid.length&&g.querySelectorAll('.pt').length===D.grid.length,'markers');
     for(let i=0;i<D.grid.length;i++){
       const a=pts.getItem(i);
       must(Math.abs((a.x-46)/523*(D.grid.length-1)-Math.log2(D.grid[i]/1000))<1e-5,'x');
       must(Math.abs((311-a.y)/2.76-D.hits[p][t][i]*100/256)<1e-4,'y');
       points++;
     }
   }
 }
 for(let t=-1;t<10;t++){
   if(t>=0)key[t].click();
   must(S.task===t,'task selection');
   for(let i=0;i<D.grid.length;i++){
     controls[i].click();
     must(S.index===i,'budget selection');
     must(document.querySelectorAll('.trace:not(.fade)').length===(t<0?20:2),'linked selection');
     [...$('bytask').rows].forEach((r,j)=>check(r,j,i));
     check($('mean').rows[0],-1,i);
     [...$('byx').rows].forEach((r,j)=>check(r,t,j));
     states++;
   }
 }
 $('clear').click();controls[4].click();
 return {points,states};
}"""


def verify(src, browser, proofs=None):
    errors = []
    page = browser.new_page(offline=True)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: errors.append(r.url[:100]) if r.url.startswith(("http:", "https:")) else None)
    page.goto(src.resolve().as_uri())
    page.evaluate("() => document.fonts.ready")
    result = page.evaluate(TEST)
    require(result == dict(states=(len(TASKS)+1)*len(GRID), points=2*len(TASKS)*len(GRID)), "Missing point")
    page.locator("#left").focus()
    page.keyboard.press("End")
    require(page.evaluate("S.index") == len(GRID)-1, "Last budget unavailable")
    page.keyboard.press("ArrowLeft")
    require(page.evaluate("S.index") == len(GRID)-2, "Penultimate budget unavailable")
    page.locator("#options button").nth(4).click()
    page.locator("#left").focus()
    page.keyboard.press("ArrowRight")
    require(page.evaluate("S.index") == 5, "Keyboard focus")
    page.keyboard.press("ArrowLeft")
    page.locator("#bytask [data-t='2']").click()
    require(page.evaluate("S.task") == 2, "Row selection")
    page.locator("#clear").click()
    page.mouse.move(0, 0)
    with page.expect_download() as dl:
        page.locator("#csv").click()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"scores.csv"
        dl.value.save_as(path)
        require(path.read_text(encoding="utf-8-sig") == page.evaluate("D.csv"), "Download differs")
    if proofs:
        proofs.mkdir(parents=True, exist_ok=True)
    for width in (320, 390, 768, 920, 1100, 1280, 1440):
        page.set_viewport_size(dict(width=width, height=900))
        layout = page.evaluate("""() => {
          const bad = [...document.querySelectorAll('#key button,footer,.tablewrap,#options')].filter(
            x=>x.scrollWidth-x.clientWidth>2).length;
          return [document.documentElement.scrollWidth,bad];
        }""")
        require(layout == [width, 0], f"Viewport {width} overflow {layout}")
        if width in (390, 1280) and proofs:
            page.screenshot(path=str(proofs/f"view-{width}.png"), full_page=True)
    if proofs:
        page.pdf(path=str(proofs/"printed.pdf"), prefer_css_page_size=True, print_background=True)
    require(not errors, str(errors))
    return result


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    cli = ArgumentParser()
    cli.add_argument("html", type=Path)
    cli.add_argument("--browser")
    cli.add_argument("--proofs", type=Path)
    args = cli.parse_args()
    with sync_playwright() as api:
        chromium = api.chromium.launch(executable_path=args.browser, headless=True,
                                       args=["--disable-gpu", "--disable-dev-shm-usage"])
        try:
            print(verify(args.html, chromium, args.proofs))
        finally:
            chromium.close()
