"use strict";

const $ = (id) => document.getElementById(id);
const CLASSES = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"];
const ICONS = ["✈️", "🚗", "🐦", "🐈", "🦌", "🐕", "🐸", "🐎", "🚢", "🚚"];
const views = {classify: "Classify image", evaluate: "Model evaluation", architecture: "Architecture", history: "History"};
const state = {ready: false, metrics: null, file: null, preview: null, result: null, busy: false, selecting: 0, history: [], allScores: false, view: "classify"};
const pct = (value, digits=1) => (Number(value)*100).toFixed(digits) + "%";
const integer = (value) => Number(value).toLocaleString();
const create = (tag, className, content) => {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (content !== undefined) el.textContent = content;
  return el;
};
const formatBytes = n => n < 1024 ? n + " B" : n < 1048576 ? (n/1024).toFixed(1) + " KB" : (n/1048576).toFixed(1) + " MB";
let toastTimer;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {$("toast").hidden=true;}, 3000);
}
function showError(message) {
  $("uploadError").textContent = message || "";
  $("uploadError").hidden = !message;
}
async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  let data;
  try { data = await response.json(); } catch { throw Error("The server returned an unreadable response. Try again."); }
  if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "The request failed. Try again.");
  return data;
}
function navigate(view, updateHash=true) {
  if (!Object.hasOwn(views, view)) view = "classify";
  state.view = view;
  document.querySelectorAll(".view").forEach(el => {el.hidden = el.id !== view;});
  document.querySelectorAll(".nav-item").forEach(el => {
    const active = el.dataset.view === view;
    el.classList.toggle("active", active);
    if (active) el.setAttribute("aria-current", "page"); else el.removeAttribute("aria-current");
  });
  $("breadcrumb").textContent = views[view];
  if (updateHash && location.hash !== "#" + view) location.hash = view;
  if (view === "evaluate" && state.metrics) requestAnimationFrame(drawChart);
  if (view === "history") renderHistory();
}
function renderClasses() {
  $("classGrid").replaceChildren(...CLASSES.map((label, i) => {
    const tile = create("div", "class-item");
    tile.dataset.label = label;
    const icon = create("span", "class-icon", ICONS[i]);
    icon.setAttribute("aria-hidden", "true");
    tile.append(icon, create("span", "", label));
    tile.classList.toggle("active", state.result?.label === label);
    return tile;
  }));
}
function renderPipeline() {
  const stages = [
    ["▧", "Input", "32 × 32 × 3"],
    ["✦", "Augment + scale", "Training-only transforms; ÷ 255"],
    ["▤", "Conv block 1", "32 filters × 2 · 16 × 16"],
    ["▤", "Conv block 2", "64 filters × 2 · 8 × 8"],
    ["▤", "Conv block 3", "128 filters × 2 · 4 × 4"],
    ["◉", "Global pool + dense", "128 features · dropout"],
    ["▥", "Softmax", "10 class probabilities"]
  ];
  $("pipeline").replaceChildren();
  stages.forEach(([icon, title, detail], i) => {
    if (i > 0) {
      const arrow = create("span", "pipeline-arrow", "→");
      arrow.setAttribute("aria-hidden", "true");
      $("pipeline").append(arrow);
    }
    const block = create("div", "pipeline-step");
    const glyph = create("span", "pipeline-visual", icon);
    glyph.setAttribute("aria-hidden", "true");
    block.append(glyph, create("strong", "", title), create("small", "", detail));
    $("pipeline").append(block);
  });
}
function updateButton() {
  $("predictButton").disabled = !state.file || !state.ready || state.busy;
  $("predictButton").classList.toggle("is-pending", state.busy);
  $("predictText").textContent = state.busy ? "Analyzing image…" : "Classify image";
  $("clearFile").disabled = state.busy;
  $("exampleSelect").disabled = !state.ready || state.busy || $("exampleSelect").options.length === 1;
  $("dropzone").setAttribute("aria-disabled", String(state.busy));
  $("fileInput").disabled = state.busy;
}
function setModelStatus(ready, text, examples=[]) {
  state.ready = ready;
  for (const id of ["headerStatus", "sideStatus"]) {
    const element = $(id);
    const dot = create("i", "status-dot");
    element.replaceChildren(dot, document.createTextNode(text));
    element.classList.toggle("ready", ready);
    element.classList.toggle("unavailable", !ready);
  }
  $("setupNotice").hidden = ready;
  $("exampleSelect").replaceChildren(new Option("Try a test image", ""));
  for (const label of CLASSES) if (examples.includes(label.toLowerCase())) {
    $("exampleSelect").add(new Option(label, label.toLowerCase()));
  }
  updateButton();
}
async function refreshModel() {
  if (window.LENSLAB_PREVIEW) {
    setModelStatus(false, "Preview mode");
    $("noticeTitle").textContent = "Frontend preview";
    $("noticeDescription").textContent = "Run the Python application and train the CNN to enable real predictions.";
    document.querySelector(".api-link").hidden = true;
    state.metrics = null;
    renderMetrics();
    return;
  }
  $("refresh").disabled = true;
  try {
    const status = await fetchJSON("/api/status");
    setModelStatus(status.ready, status.ready ? "Model ready" : "Training required", status.examples || []);
    $("noticeTitle").textContent = "Train your model to get started";
    $("noticeDescription").textContent = status.message || "Once training is complete, real predictions and test-set metrics will appear here.";
    const result = await fetchJSON("/api/metrics");
    state.metrics = result.available ? result.metrics : null;
  } catch (err) {
    setModelStatus(false, "Server unavailable");
    $("noticeTitle").textContent = "Cannot connect to the inference service";
    $("noticeDescription").textContent = "Start the app with uvicorn app.main:app, then refresh.";
    state.metrics = null;
  } finally {
    $("refresh").disabled = false;
    renderMetrics();
  }
}
function clearResult() {
  state.result = null;
  state.allScores = false;
  $("resultContent").hidden = true;
  $("emptyResults").hidden = false;
  renderClasses();
}
function clearFile() {
  state.selecting += 1;
  if (state.preview) URL.revokeObjectURL(state.preview);
  state.file = null; state.preview = null;
  $("previewImage").removeAttribute("src");
  $("previewImage").hidden = true;
  $("dropBody").hidden = false;
  $("dropzone").classList.remove("has-image");
  $("fileRow").hidden = true;
  $("fileInput").value = "";
  clearResult(); showError(null); updateButton();
}
async function selectFile(file) {
  if (!file || state.busy) return;
  const selection = ++state.selecting;
  showError(null);
  if (!file.size || file.size > 10*1024*1024) { showError("Choose a non-empty image smaller than 10 MB."); return; }
  if (file.type && !["image/jpeg","image/png","image/webp"].includes(file.type)) {showError("Please select a JPEG, PNG or WebP image."); return;}
  if (!file.type && !/\.(jpe?g|png|webp)$/i.test(file.name)) {showError("Please select a JPEG, PNG or WebP image."); return;}
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (selection !== state.selecting) { URL.revokeObjectURL(url); return; }
    if (image.naturalWidth * image.naturalHeight > 20_000_000) throw Error("Image exceeds the 20 megapixel limit.");
    if (state.preview) URL.revokeObjectURL(state.preview);
    state.preview = url; state.file = file;
    $("previewImage").src = url; $("previewImage").hidden = false;
    $("dropBody").hidden = true; $("dropzone").classList.add("has-image");
    $("fileName").textContent = file.name;
    $("fileInfo").textContent = formatBytes(file.size) + " · " + image.naturalWidth + " × " + image.naturalHeight;
    $("fileRow").hidden = false;
    clearResult(); updateButton();
  } catch (err) {
    URL.revokeObjectURL(url);
    if (selection === state.selecting) showError(err.message === "Image exceeds the 20 megapixel limit." ? err.message : "This image could not be opened. Try another file.");
  }
}
async function predict() {
  if (!state.ready || !state.file || state.busy) return;
  const file = state.file;
  state.busy = true; showError(null); clearResult(); updateButton();
  try {
    const form = new FormData();
    form.append("image", file);
    const result = await fetchJSON("/api/predict", {method:"POST", body:form});
    state.result = result;
    state.history.unshift({filename:file.name, label:result.label, confidence:result.confidence, elapsed_ms:result.elapsed_ms, timestamp:new Date().toISOString()});
    if (state.history.length > 100) state.history.pop();
    renderResult();
    renderHistory();
  } catch (err) {
    showError(err.message || "Classification failed.");
  } finally {
    state.busy = false; updateButton();
  }
}
function renderResult() {
  const r = state.result;
  if (!r) return;
  $("emptyResults").hidden = true;
  $("resultContent").hidden = false;
  $("topLabel").textContent = r.label;
  $("topConfidence").textContent = pct(r.confidence);
  $("confidenceRing").style.setProperty("--angle", Math.min(360, Math.max(0, r.confidence*360))+"deg");
  $("confidenceNote").textContent = "Highest scoring class";
  $("elapsed").textContent = r.elapsed_ms+" ms";
  $("dimensions").textContent = r.width+" × "+r.height;
  renderScores(); renderClasses();
}
function renderScores() {
  if (!state.result) return;
  const all = state.result.probabilities;
  const rows = state.allScores ? all : all.slice(0,5);
  $("scores").replaceChildren(...rows.map(({label, probability}) => {
    const row = create("div", "score-row");
    const track = create("div","score-track");
    track.setAttribute("role","progressbar");
    track.setAttribute("aria-label", label+" probability");
    track.setAttribute("aria-valuemin","0"); track.setAttribute("aria-valuemax","100");
    track.setAttribute("aria-valuenow",String(Math.round(probability*100)));
    const fill = create("div","score-fill"); fill.style.width = Math.max(0, Math.min(100, probability*100))+"%";
    track.append(fill);
    row.append(create("span","score-label",label),track,create("span","score-percent",pct(probability)));
    return row;
  }));
  $("toggleScores").textContent = state.allScores ? "Show top 5" : "Show all 10";
}
function table(headers, rows, className) {
  const tbl = create("table",className);
  const head = tbl.createTHead().insertRow();
  for(const value of headers){const th=create("th","",value);th.scope="col";head.append(th);}
  const body = tbl.createTBody();
  for(const values of rows){
    const row=body.insertRow();
    for(const value of values) row.insertCell().textContent=String(value);
  }
  return tbl;
}
function renderHistory(){
  const count=state.history.length;
  $("historyCount").textContent=count+" prediction"+(count===1?"":"s");
  $("clearHistory").disabled=count===0;
  $("historyEmpty").hidden=count!==0;
  $("historyTable").hidden=count===0;
  if(count) $("historyTable").replaceChildren(table(["Image","Prediction","Confidence","Inference","Time"], state.history.map(x=>[x.filename,x.label,pct(x.confidence),x.elapsed_ms+" ms",new Date(x.timestamp).toLocaleTimeString()]),"report-table"));
}
function renderMetrics(){
  const m=state.metrics;
  $("overviewAccuracy").textContent=m?pct(m.accuracy):"—";
  $("accuracyNote").textContent=m?integer(m.test_count)+" held-out images":"Training required";
  document.querySelectorAll("[data-metric]").forEach(el=>{el.textContent=m?pct(m[el.dataset.metric]):"—";});
  $("downloadMetrics").disabled=!m;
  $("metricsEmpty").hidden=!!m;
  $("evaluationContent").hidden=!m;
  if(!m)return;
  $("dataSummary").replaceChildren(...[["Dataset",m.dataset],["Train",integer(m.train_count)],["Validation",integer(m.validation_count)],["Test",integer(m.test_count)],["Parameters",integer(m.parameters)],["Best epoch",m.best_epoch+" / "+m.epochs_run]].map(([label,value])=>{const el=create("div");el.append(create("span","",label),create("strong","",value));return el;}));
  renderMatrix();
  const report=m.classification_report;
  $("report").replaceChildren(table(["Class","Precision","Recall","F1-score","Support"],m.classes.map(label=>[label,pct(report[label].precision),pct(report[label].recall),pct(report[label]["f1-score"]),integer(report[label].support)]),"report-table"));
  if(state.view==="evaluate")requestAnimationFrame(drawChart);
}
function renderMatrix() {
  const m=state.metrics;
  if(!m)return;
  const percentage=$("matrixMode").value==="percent";
  const short=["Air","Auto","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"];
  const tbl=create("table","matrix-table");
  const head=tbl.createTHead().insertRow();
  head.append(create("th","","Actual ↓"));
  short.forEach((label,i)=>{const th=create("th","",label);th.scope="col";th.title=m.classes[i];head.append(th);});
  const body=tbl.createTBody();
  const max=Math.max(1,...m.confusion_matrix.flat());
  m.confusion_matrix.forEach((line,r)=>{
    const row=body.insertRow();
    const th=create("th","",short[r]);th.scope="row";th.title=m.classes[r];row.append(th);
    const sum=line.reduce((a,b)=>a+b,0)||1;
    line.forEach((count,c)=>{
      const strength=percentage?count/sum:count/max;
      const cell=row.insertCell();
      cell.textContent=percentage?pct(count/sum,0):String(count);
      cell.style.backgroundColor="rgb("+[245-137*strength,243-157*strength,255-32*strength].map(Math.round).join(",")+")";
      cell.style.color=strength>.6?"white":"#4b456b";
      cell.title=m.classes[r]+" → "+m.classes[c]+": "+count+" ("+pct(count/sum)+")";
      cell.setAttribute("aria-label",cell.title);
    });
  });
  $("matrix").replaceChildren(tbl);
}
function drawChart() {
  if(!state.metrics||state.view!=="evaluate")return;
  const canvas=$("historyChart"),bounds=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
  if(bounds.width<1)return;
  canvas.width=Math.round(bounds.width*dpr);canvas.height=Math.round(bounds.height*dpr);
  const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);
  const width=bounds.width,height=bounds.height,metric=$("chartMetric").value;
  const training=state.metrics.history[metric]||[],validation=state.metrics.history["val_"+metric]||[];
  if(!training.length||!validation.length)return;
  const max=metric==="accuracy"?1:Math.max(0.1,...training,...validation)*1.05;
  const pad={l:42,r:13,t:12,b:29};
  const plotW=width-pad.l-pad.r,plotH=height-pad.t-pad.b;
  ctx.font="10px Segoe UI, sans-serif";ctx.fillStyle="#858ea1";ctx.strokeStyle="#e9ebf2";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const y=pad.t+plotH*(i/4),v=max*(1-i/4);
    ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(width-pad.r,y);ctx.stroke();
    ctx.textAlign="right";ctx.textBaseline="middle";ctx.fillText(metric==="accuracy"?Math.round(v*100)+"%":v.toFixed(2),pad.l-7,y);
  }
  const xAt=(i)=>pad.l+(training.length===1?plotW/2:plotW*i/(training.length-1));
  const indexes=Array.from(new Set([0,Math.floor((training.length-1)/3),Math.floor(2*(training.length-1)/3),training.length-1]));
  ctx.textAlign="center";ctx.textBaseline="top";
  indexes.forEach(i=>ctx.fillText(String(i+1),xAt(i),height-pad.b+9));
  function line(values,color){
    ctx.beginPath();ctx.lineWidth=2.4;ctx.strokeStyle=color;ctx.lineJoin="round";ctx.lineCap="round";
    values.forEach((v,i)=>{const x=xAt(i),y=pad.t+plotH*(1-v/max);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});
    ctx.stroke();ctx.fillStyle=color;
    values.forEach((v,i)=>{if(values.length<20||i===values.length-1){ctx.beginPath();ctx.arc(xAt(i),pad.t+plotH*(1-v/max),2.5,0,Math.PI*2);ctx.fill();}});
  }
  line(training,"#7864e9");line(validation,"#21ad95");
  $("historyNote").textContent="Best checkpoint selected using validation loss (epoch "+state.metrics.best_epoch+").";
  $("historyValues").textContent=training.map((v,i)=>"Epoch "+(i+1)+": training "+v.toFixed(4)+", validation "+validation[i].toFixed(4)).join("; ");
}

document.querySelectorAll(".nav-item").forEach(button=>button.addEventListener("click",()=>navigate(button.dataset.view)));
document.querySelectorAll("[data-goto]").forEach(button=>button.addEventListener("click",()=>navigate(button.dataset.goto)));
window.addEventListener("hashchange",()=>navigate(location.hash.slice(1),false));
$("dropzone").addEventListener("click",()=>{if(!state.busy)$("fileInput").click();});
$("dropzone").addEventListener("keydown",event=>{if(["Enter"," "].includes(event.key)){event.preventDefault();if(!state.busy)$("fileInput").click();}});
$("dropzone").addEventListener("dragover",event=>{event.preventDefault();if(!state.busy)$("dropzone").classList.add("dragging");});
$("dropzone").addEventListener("dragleave",()=>$("dropzone").classList.remove("dragging"));
$("dropzone").addEventListener("drop",event=>{event.preventDefault();$("dropzone").classList.remove("dragging");if(!state.busy)selectFile(event.dataTransfer.files[0]);});
$("fileInput").addEventListener("change",event=>{selectFile(event.target.files[0]);event.target.value="";});
$("clearFile").addEventListener("click",clearFile);
$("predictButton").addEventListener("click",predict);
$("toggleScores").addEventListener("click",()=>{state.allScores=!state.allScores;renderScores();});
$("refresh").addEventListener("click",refreshModel);
$("copyCommand").addEventListener("click",async()=>{try{await navigator.clipboard.writeText("python train.py");toast("Training command copied.");}catch{toast("Run python train.py in your terminal.");}});
$("exampleSelect").addEventListener("change",async(event)=>{
  const label=event.target.value;event.target.value="";
  if(!label||state.busy)return;
  const selection=++state.selecting;
  try{
    const response=await fetch("/api/examples/"+encodeURIComponent(label));
    if(!response.ok)throw Error("Example not available.");
    const blob=await response.blob();
    if(selection===state.selecting)await selectFile(new File([blob],label+"-test.png",{type:"image/png"}));
  }catch(err){if(selection===state.selecting)showError(err.message);}
});
$("chartMetric").addEventListener("change",drawChart);
$("matrixMode").addEventListener("change",renderMatrix);
window.addEventListener("resize",()=>{if(state.view==="evaluate")drawChart();});
$("clearHistory").addEventListener("click",()=>{state.history=[];renderHistory();toast("History cleared.");});
$("downloadMetrics").addEventListener("click",()=>{
  if(!state.metrics)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(state.metrics,null,2)],{type:"application/json"}));
  const a=create("a");a.href=url;a.download="lenslab-metrics.json";document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

renderClasses();renderPipeline();renderHistory();navigate(location.hash.slice(1),false);refreshModel();
