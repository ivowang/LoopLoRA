"""Check every chart marker, available budget, table and CSV in an offline browser."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import HERE, check
from .viewer import dataset


TEST = """key=>{
 const verify=(x,label)=>{if (!x)throw Error(label)};
 document.getElementById(key).click();
 const data=D[key],holder=document.querySelector("tbody");
 let marks=0,checks=0;
 for(const budget of data.budgets) {
   const selector=document.getElementById("budget");
   selector.value=String(budget);
   selector.dispatchEvent(new Event("change"));
   verify(holder.rows.length===data.tasks.length,"Task count");
   for(let i=0;i<data.tasks.length;i++){
     const row=holder.rows[i];
     row.querySelector("button").click();
     verify(row.classList.contains("active") && +document.querySelector("#task").value===i,"Task selection");
     for(let m=0;m<2;m++){
       const result=data.models[m][budget],panel=document.querySelectorAll("article")[m];
       const printed=result?result.scores[i].display:["—","—","—"];
       verify(printed.every((s,j)=>row.cells[2+4*m+j].textContent===s),"Printed score");
       if(result)verify(printed.every(s=>panel.querySelector(".readout").textContent.includes(s)),"Selection");
       checks++;
       if(budget!==data.initial)continue;
       const svg=panel.querySelector("svg"), observed=svg.querySelectorAll("[data-budget]");
       verify(observed.length===Object.keys(data.models[m]).length*2,"Missing marker");
       const found=new Set();
       for(const shape of observed){
         const b=+shape.dataset.budget,arm=+shape.dataset.arm;
         const bb=shape.getBBox(), cx=bb.x+bb.width/2,cy=bb.y+bb.height/2;
         const exposure=1000*2**((cx-34)/(svg.clientWidth-54)*9);
         const score=(svg.clientHeight-32-cy)*100/(svg.clientHeight-54);
         verify(Math.abs(exposure/b-1)<1e-5,"Unexpected abscissa");
         verify(Math.abs(score-data.models[m][b].scores[i].values[arm])<1e-4,"Incorrect ordinate");
         found.add(b+"/"+arm); marks++;
       }
       verify(found.size===observed.length,"Duplicate marker");
       for(const circle of svg.querySelectorAll("circle[data-budget]")){
         const rect=svg.querySelector('rect[data-budget="'+circle.dataset.budget+'"]');
         const a=circle.getBoundingClientRect(),b=rect.getBoundingClientRect();
         const gap=Math.abs((a.top+a.bottom-b.top-b.bottom)/2);
         verify(gap>3 || a.width>=b.width+2.5,"Mixed marker hidden behind diamond");
       }
       const segments=svg.querySelectorAll("[data-to]");
       for(const el of segments){
         const b=+el.dataset.to;
         verify(data.models[m][b]&&data.models[m][b/2],"Bridged missing budget");
       }
       verify(segments.length===Object.keys(data.models[m]).filter(b=>data.models[m][b/2]).length*2,"Line count");
     }
   }
 }
 return {marks,checks};
}"""


def verify(path, browser, proofs=None):
    page = browser.new_page(offline=True)
    errors = []
    page.on("pageerror",lambda error:errors.append(str(error)))
    page.goto(path.resolve().as_uri())
    if proofs:
        proofs.mkdir(parents=True, exist_ok=True)
    for key in ("trace","crg"):
        data = dataset(key,False)
        if not data["budgets"]:
            check(page.locator("#"+key).is_disabled(), "Unmeasured benchmark enabled")
            continue
        check(page.evaluate("key=>D[key]",key) == json.loads(json.dumps(data)),
              "Stale data embedded in comparison")
        print(key,page.evaluate(TEST,key))
        with TemporaryDirectory() as d:
            with page.expect_download() as dl:
                page.locator("#save").click()
            file=Path(d)/"scores.csv"
            dl.value.save_as(file)
            check(file.read_text(encoding="utf-8-sig")==data["csv"], "Changed CSV")
        page.locator("#"+key).click()
        for width in (320,390,675,676,736,900,901,1024,1280):
            page.set_viewport_size({"width":width,"height":860})
            page.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(1))))")
            check(page.evaluate("""() => {
              const fits=document.documentElement.scrollWidth<=window.innerWidth+1;
              return fits && [...document.querySelectorAll(".chart")].every(svg=>{
                const ticks=[...svg.querySelectorAll("text")].filter(t=>t.textContent.endsWith("k"))
                  .map(t=>t.getBoundingClientRect()).sort((a,b)=>a.left-b.left);
                return ticks.every((a,j)=>!j||ticks[j-1].right<a.left);
              });
            }"""),f"Layout overflow at {width}")
            if proofs and width in (320,1280):
                page.screenshot(path=str(proofs/f"{key}-{width}.png"),full_page=True)
    page.close()
    check(not errors,str(errors))


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    cli=ArgumentParser()
    cli.add_argument("--html",type=Path,default=HERE/"report"/"comparison.html")
    cli.add_argument("--browser")
    cli.add_argument("--proofs",type=Path)
    args=cli.parse_args()
    with sync_playwright() as api:
        browser=api.chromium.launch(executable_path=args.browser,headless=True,
                                    args=["--disable-gpu","--disable-dev-shm-usage"])
        try:
            verify(args.html,browser,args.proofs)
        finally:
            browser.close()
