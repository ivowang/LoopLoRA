// Offline browser check for the generated paper companion. Requires Playwright.
const fs = require("node:fs")
const path = require("node:path")
const {pathToFileURL} = require("node:url")
const playwright = require(process.env.PW_LIB || "playwright")
const address = path.resolve(process.argv[2] || "experiments/shared_loop/report/trajectories.html")
const captures = process.argv[3]

async function main(){
  const browser = await playwright.chromium.launch({
    headless:true, executablePath:process.env.PW_CHROMIUM, args:["--disable-gpu","--disable-dev-shm-usage"]})
  try {
    const p = await browser.newPage({offline:true,viewport:{width:1160,height:1100}})
    const errors=[]
    p.on("pageerror",e=>errors.push(e.message))
    await p.goto(pathToFileURL(address).href)
    if(captures) fs.mkdirSync(captures,{recursive:true})
    const counts=[]
    for (const width of [1160,736,390,320]){
      await p.setViewportSize({width,height:width>800?1100:1350})
      await p.emulateMedia({colorScheme:width===736?"dark":"light"})
      await p.selectOption("#setting",width>800?"ouro-trace":"inkling-crg")
      await p.selectOption("#method","lag-sd-lora")
      await p.locator("[data-mode=d]").click()
      await p.evaluate(()=>scrollTo(0,0))
      if(captures) await p.screenshot({path:path.join(captures,"companion-"+width+".png"),fullPage:true})
      const count = await p.evaluate(()=>{
        const get=id=>document.getElementById(id)
        const src=JSON.parse(get("results").textContent)
        function choose(key,v){
          get(key).value=v
          get(key).dispatchEvent(new Event("change",{bubbles:true}))
          if(get(key).value!==v)throw Error(key+" unavailable")
        }
        function check(value,shown,exact){
          const num=Number(shown.replace("−","-"))
          if(!Number.isFinite(num)||Math.abs(num-value)>(exact?.000501:.00501))
            throw Error("Wrong displayed value "+shown+" vs "+value)
        }
        let n=0
        for(const [setting,record] of Object.entries(src.results)){
          choose("setting",setting)
          const exact=setting.endsWith("-crg")
          const T=record.tasks.length
          for(const [pair,interval] of Object.entries(record.paired)){
            const [method,control]=pair.split("/")
            choose("method",method)
            choose("control",control)
            const summary=get("summary"),A=record.matrices[method],B=record.matrices[control]
            if(summary.rows.length!==5||get("allScores").rows.length!==11) throw Error("Missing summary rows")
            for(const [k,j] of Object.keys(src.metrics).map((k,i)=>[k,i+1])){
              check(interval[k][0],summary.rows[3].cells[j].textContent,exact)
              check(record.metrics[method][k],summary.rows[1].cells[j].textContent,exact)
              check(record.metrics[control][k],summary.rows[2].cells[j].textContent,exact)
            }
            check(interval.F[0]-interval.I[0],get("changes").rows[T].cells[4].textContent,exact)
            for(const view of ["a","b","d"]){
              document.querySelector("[data-mode="+view+"]").click()
              const grid=get("grid")
              if(grid.rows.length!==T+1)throw Error("Wrong row count")
              for(let i=0;i<T;i++){
                const row=grid.rows[i+1]
                if(row.cells.length!==T+1) throw Error("Wrong column count")
                for(let j=0;j<T;j++){
                  const text=row.cells[j+1].textContent
                  check(view==="a"?A[i][j]:view==="b"?B[i][j]:A[i][j]-B[i][j],text,exact)
                }
              }
              grid.rows[2].cells[T].querySelector("button").click()
              if(!get("inspect").textContent.includes(record.tasks[T-1])||
                 !get("curveTitle").textContent.includes(record.tasks[T-1])||
                 get("path").querySelectorAll("polyline").length!==2)throw Error("Task selection not linked")
              if(document.documentElement.scrollWidth>window.innerWidth+1)throw Error("Viewport overflow at "+window.innerWidth)
            }
            n++
          }
        }
        return n
      })
      counts.push(count)
      if(count!==116)throw Error("Missing planned contrasts")
    }
    if(errors.length)throw Error(errors[0])
    console.log("Offline widths checked 1160, 736, 390, 320. Verified paired contrasts",counts.join(", "))
  }finally{
    await browser.close()
  }
}
main().catch(e=>{console.error(e);process.exitCode=1})
