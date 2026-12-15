"use strict";

const $ = s => document.querySelector(s);
const main = $("#content");
const tabs = { Overview:"monitor", Gases:"molecule", Mine:"mine", Models:"model", Safety:"safety" };
const overview = ["MQ4_CH4_ppm","MQ7_CO_ppm","PM25_Dust_ugm3","temp","vibration_pulses"];
const specs = {...catalog.Gases, ...catalog.Mine, ...catalog.Models};
const modelLinks = {
  ch4_severity:"MQ4_CH4_ppm", co_severity:"MQ7_CO_ppm", co2_severity:"MG811_CO2_ppm",
  h2_severity:"H2_ppm", h2s_severity:"MQ136_H2S_ppm", shock_level:"vibration_pulses",
  shock_alert:"vibration_pulses", nh3_hazard:"MQ135_NH3_ppm", co2_hazard:"MG811_CO2_ppm",
  collapse_imminent:"ultrasonic_distance", vibration_hazard:"predicted_ppv"
};
const modelNames = {
  multi_gas_detector:"Eight-gas detector", mine_baseline_iforest:"Clean-air baseline",
  part1_warmup:"Sensor warm-up", smoke_env_hazard:"Smoke and heat", mq4_gas_classification:"MQ4 gas class",
  nh3_hazard:"Ammonia alarm", co2_hazard:"Carbon dioxide alarm",
  gas_hazard_lpg_cng:"LPG and CNG alarm", gas_hazard_co_nox_c6h6:"CO, nitrogen oxides and benzene"
};
const tasks = [
  ["mine","Find the escape routes and meeting point."],
  ["safety","Check protective gear and self-rescue equipment."],
  ["nodes","Confirm how to contact the person in charge."]
];
const checked = new Set();
const histories = new Map();
let nodes = [], alerts = [], metadata = {}, tick = 0;
let section = "Overview", page = 0, block = 0, focus = null, overlay = "", inspect = null;
let fahrenheit = false;
const stack = [];
const esc = v => String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const title = s => s[0].toUpperCase() + s.slice(1);
const mark = level => icon(["danger","warning","review"].includes(level) ? "warning" : level);
const state = node => node.alerts[0]?.severity || "normal";
const levelName = level => ({review:"Check",fault:"Fault"}[level] || title(level));
const selected = () => nodes.find(n => n.id === focus);
const numeric = v => typeof v === "number" && Number.isFinite(v);
function keysFor() {
  if (section !== "Overview") return Object.keys(catalog[section] || {});
  // Keep customary positions where possible. Reserve rows for alarms outside
  // the default five, including alarms on nodes in the next column group.
  const active = [...new Set(alerts.map(a=>a.key).filter(k=>Object.hasOwn(specs,k)))].slice(0,5);
  const keys = [...overview];
  for (const key of active) {
    if (!keys.includes(key)) keys[keys.findLastIndex(k=>!active.includes(k))] = key;
  }
  return keys;
}
const button = (action, body, key = "", cls = "", label = "") =>
  `<button data-action="${action}" data-key="${esc(key)}" class="${cls}" ${label ? `aria-label="${esc(label)}"` : ""}>${body}</button>`;

function nameOf(node) {
  const short = node.name.replace(node.tunnel + "_","").replace(/^NODE_(\d+)$/i, "Node $1");
  return nodes.some(n => n !== node && n.name.replace(n.tunnel + "_","").replace(/^NODE_(\d+)$/i,"Node $1") === short)
    ? node.location : short;
}

function spec(key) {
  if (Object.hasOwn(specs,key)) return specs[key];
  if (key.endsWith("_severity_dl_best")) return [key.split("_")[0].toUpperCase()+" level","level","model"];
  if (key.endsWith("_over_tlv")) return [key.split("_")[0].toUpperCase()+" over limit","flag","model"];
  return [key.replaceAll("_"," "),key.endsWith("_ppm") ? "ppm" : "", "model"];
}

function valueOf(node, key) {
  if (!node?.timestamp) return null;
  for (const source of [node.readings,node.predictions,node.extra]) {
    if (source && Object.hasOwn(source,key)) return source[key];
  }
  return null;
}

function measure(node, key) {
  const [label, units, symbol, rule] = spec(key);
  const raw = valueOf(node,key);
  const value = fahrenheit && key === "temp" && numeric(raw) ? raw * 1.8 + 32 : raw;
  let unit = fahrenheit && key === "temp" ? "°F" : units;
  const issue = node.alerts.find(a => a.key === key);
  let level = issue?.severity || (node.missing?.includes(key) ? "fault" : value == null ? "missing" : rule ? "normal" : "reading");
  let text = "—";
  if (units === "level") {
    unit = "";
    const severity = ["normal","warning","critical"][value] ||
      ({l1:"normal",l2:"warning",l3:"critical",critical:"critical",warning:"warning",danger:"danger"})[String(value).toLowerCase()];
    if (severity) {
      level = severity;
      text = title(level);
    } else if (value != null) text = String(value);
  } else if (units === "flag" || units === "presence") {
    unit = "";
    if (value != null) {
      const yes = [1,true,"1","true"].includes(value);
      text = units === "presence" ? (yes ? "Detected" : "No") : (yes ? "Yes" : "No");
      if (yes && modelLinks[key]) level = node.alerts.find(a => a.key === modelLinks[key])?.severity || level;
    }
  } else if (numeric(value)) {
    const digits = ["MQ4_CH4_ppm","MG811_CO2_ppm","vibration_pulses"].includes(key) ? 0 :
      Math.abs(value) < 1 ? 3 : Math.abs(value) < 5 ? 2 : 1;
    text = formatNumber(value,digits);
    if (value && Number(text) === 0) text = value.toExponential(1);
  } else if (value != null) text = String(value).replaceAll("_"," ");
  return {key,label,unit,symbol,rule,raw,value,text,level};
}

function trend(node, key, large = false) {
  if (!node.timestamp) return "";
  const samples = histories.get(node.id) || [];
  const values = samples.map(n => n.values[key]);
  const start = values.findLastIndex(v => !numeric(v)) + 1;
  const series = values.slice(start);
  if (series.length < 2) return "";
  const low = Math.min(...series), high = Math.max(...series);
  const points = series.map((v,i) => [
    97 * i / (series.length-1), high === low ? 50 : 80 - 62 * (v-low)/(high-low)
  ]);
  const path = points.map(([x,y],i) => (i ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1)).join("");
  const graph = `<span class="trace" style="--end:${points.at(-1)[1]}%" aria-hidden="true">
    <svg viewBox="0 0 100 100" preserveAspectRatio="none">
      <path d="${path}V100H0Z" fill="currentColor" opacity=".08"/>
      <path d="${path}" fill="none" vector-effect="non-scaling-stroke" stroke="currentColor" stroke-linejoin="round"/>
    </svg></span>`;
  if (!large) return graph;
  const duration = Math.round((node.timestamp - samples[start].timestamp) / 1000);
  const format = n => Number((key === "temp" && fahrenheit ? 32 + 1.8*n : n).toPrecision(5));
  return `<div class="graph">${graph}</div><div class="line"><span>Last ${duration} s</span><span>Min ${format(low)} · Max ${format(high)}</span></div>`;
}

function paintAlarm() {
  const first = alerts[0], severity = first?.severity || "normal";
  const banner = $("#banner");
  banner.className = severity;
  $("#severity").textContent = first ? levelName(severity).toUpperCase() : "MONITORING";
  const m = first && measure(first.node, first.key);
  const value = m && numeric(m.value) && !["level","flag","presence"].includes(spec(first.key)[1])
    ? `<b>${esc(m.text)} ${esc(m.unit)}</b>` : "";
  $("#cause").innerHTML = first
    ? `<strong>${esc(nameOf(first.node))}</strong><span>${first.last ? "Last alarm · " : ""}${esc(first.title)}</span>${value}`
    : "No active alerts";
  $("#count").innerHTML = icon("alerts") + (alerts.length || "No") + (alerts.length === 1 ? " alert" : " alerts") + icon("next");
  const message = alerts.map(a => [a.severity, a.node.location, a.last ? "last reported" : "", a.title].join(" ")).join(". ");
  if ($("#announce").textContent !== message) $("#announce").textContent = message;
  $("#mode").textContent = !feed ? "DEMO" : nodes.some(n => !n.timestamp) ? "FAULT" : jetsonMode ? "JETSON" : "FEED";
  $("#scope").innerHTML = icon("nodes") + `<span>${selected() ? esc(nameOf(selected())) : "All nodes ("+nodes.length+")"}</span>${icon("down")}`;
}

function nodeHeader(node, index) {
  const level = state(node);
  const complete = Object.keys(catalog.Gases).every(key=>valueOf(node,key)!=null);
  const label = level === "normal" && !complete ? "No alerts" : levelName(level);
  return button("node", `<span class="dial">${mark(level)}</span><span class="node-label"><b>${esc(nameOf(node))}</b>
    <small>${!node.timestamp ? "Signal lost" : label}</small></span>${icon("next")}`,
    index, "node " + level, node.location + " " + label + " details");
}

function matrix() {
  const keys = keysFor();
  const pages = Math.ceil(keys.length / 5);
  const slice = keys.slice(page*5,page*5+5);
  const visible = selected() ? [selected()] : nodes.slice(block * 3,block * 3 + 3);
  const multiple = nodes.length > 3 && !selected();
  const indexHead = pages > 1 ?
    `<div class="pager">${button("prev",icon("left"),"","","Previous readings")}
      ${button("groups",`${page+1} / ${pages}${icon("down")}`,"","","Browse all " + section)}
      ${button("next",icon("next"),"","","Next readings")}</div>` :
    button(multiple ? "next-block" : selected() ? "home" : "summary",
      selected() ? icon("back")+"All nodes" : multiple ? `Nodes ${block*3+1}–${block*3+visible.length} / ${nodes.length} ${icon("next")}` :
      icon("list")+"Site summary"+icon("next"), "", "readings");
  const labels = slice.map(key => {
    const m = measure(visible[0],key);
    return button("compare", `${icon(m.symbol)}<span>${m.label}</span><small>${m.unit}</small>`,key,"metric");
  }).join("");
  const columns = visible.map(node => {
    const idx = nodes.indexOf(node);
    const rows = slice.map(key => {
      const m = measure(node,key);
      const hazard = priority.slice(0,-1).includes(m.level);
      const chart = !["flag","level","presence"].includes(spec(key)[1]) && numeric(m.value) ? trend(node,key) : "";
      const valueClass = /^[A-Za-z]/.test(m.text) ? "word" : m.text.length>6 ? "long" : "";
      return button("detail", `<b class="${valueClass}">${esc(m.text)}</b>
        ${visible.length === 1 ? `<span class="caption">${labelFor(m.level)}</span>` : ""}
        ${hazard ? mark(m.level) : ""}${chart}`,
        idx + ":" + key,"cell "+m.level, [node.location,m.label,m.text,m.unit,labelFor(m.level)].join(" "));
    }).join("");
    return `<div class="column">${nodeHeader(node,idx)}${rows}</div>`;
  }).join("");
  return `<div class="matrix ${visible.length === 1 ? "single" : ""}" style="--n:${visible.length}">
    <div class="column labels">${indexHead}${labels}</div>${columns}</div>`;
}

function labelFor(level) {
  return ({reading:"Reading only", missing:"No data", normal:"Normal"})[level] || levelName(level);
}

function heading(text,more="") {
  return `<div class="heading">${button("back",icon("back")+"Back")}<h1>${esc(text)}</h1>${more}</div>`;
}

function summary() {
  const channels = [...new Set([...overview,...Object.keys(catalog.Gases),...Object.keys(catalog.Mine),
    ...nodes.flatMap(n => Object.keys(n.readings).filter(k => numeric(n.readings[k])))])];
  const rows = channels.map(key => {
    const values = nodes.map(n=>({n,m:measure(n,key)})).filter(x=>numeric(x.m.value));
    const lowFirst = ["min_distance","velocity","O2_pct","air_velocity_mps"].includes(key);
    const risk = level => priority.includes(level) ? priority.indexOf(level) : priority.length;
    values.sort((a,b)=>risk(a.m.level)-risk(b.m.level) || (lowFirst ? 1 : -1)*(a.m.value-b.m.value));
    if (!values.length) return {level:"missing",html:menu("compare",spec(key)[0],"No data",key,"missing")};
    const {n,m} = values[0];
    const row = menu("compare",m.label,`${nameOf(n)} · ${m.text} ${m.unit} · ${labelFor(m.level)}`,key,m.level);
    return {level:m.level,html:row};
  });
  const rank = [...priority,"reading","missing"];
  rows.sort((a,b)=>rank.indexOf(a.level)-rank.indexOf(b.level));
  return heading("Site summary",button("nodes",nodes.length+" nodes")) +
    '<p>Highest alert first. Ties show the highest value, or lowest oxygen, airflow, clearance or wall speed.</p>' +
    rows.map(row=>row.html).join("");
}

function menu(action, name, detail, key, level = "reading", symbol = "") {
  return button(action, `${symbol ? icon(symbol) : priority.includes(level) ? mark(level) : ""}
    <strong>${esc(name)}</strong><span>${esc(detail)}</span>${icon("next")}`,key,"menu "+level);
}

function comparison() {
  const key = inspect.key;
  return heading(spec(key)[0]) + nodes.map((n,i) => {
    const m = measure(n,key);
    return menu("detail",n.location,`${m.text} ${m.unit} · ${labelFor(m.level)}`,i+":"+key,m.level);
  }).join("");
}

function details() {
  const node = nodes[inspect.idx], key = inspect.key, m = measure(node,key);
  const rule = m.rule ? "Project rule · " + m.rule + " " + spec(key)[1] : "";
  const info = node.alerts.find(a => a.key === key);
  const raw = numeric(m.raw) ? Number(m.raw.toPrecision(8)) : m.raw;
  const caption = [key,raw, spec(key)[1]].filter(v=>v!=null).join(" ");
  const mismatch = node.predictions["local."+key];
  return heading(nameOf(node)+" · "+m.label, button("compare","All nodes",key)) +
    `<article class="detail ${m.level}">
      <div class="line"><h2>${esc(m.text)} ${esc(m.unit)}</h2><b>${labelFor(m.level)} ${info?.last ? "· Last alert" : ""}</b></div>
      ${rule ? `<p>${esc(rule)}</p>` : ""}
      ${mismatch != null ? `<p>Local model returned ${esc(mismatch)}. The incoming result differs.</p>` : ""}
      ${trend(node,key,true)}
      <p>${esc(caption)}</p>
    </article>`;
}

function nodeList() {
  const n = Math.ceil(nodes.length/3);
  return heading("All nodes",button("home","Overview")) +
    menu("summary","Site summary","All readings","","reading","pulse") +
    menu("fields","Compare any value","All nodes","","reading","list") +
    Array.from({length:n},(_,i) => n>1 ? menu("block","Compare nodes",`${3*i+1} – ${Math.min(3*i+3,nodes.length)}`,i,"reading","monitor") : "").join("") +
    nodes.map((node,i) => menu("node",node.location,
      node.timestamp ? levelName(state(node)) + (node.alerts.length ? " · " + node.alerts[0].title : "") : "Signal lost", i,state(node))).join("");
}

function fields() {
  return heading("Compare any value") + ["readings","predictions","extra"].map(source => {
    const keys = [...new Set(nodes.flatMap(n => Object.keys(n[source] || {})))];
    if (!keys.length) return "";
    return `<p>${({readings:"Readings",predictions:"Model outputs",extra:"Other data"})[source]}</p>` +
      keys.map(key => {
        const a = alerts.find(item=>item.key===key);
        const caption = a ? nameOf(a.node)+" · "+levelName(a.severity) : "";
        return menu("compare",key,caption,key,a?.severity || "reading",spec(key)[2]);
      }).join("");
  }).join("");
}

function nodeView() {
  const n = nodes[inspect.idx];
  const time = n.timestamp ? new Date(n.timestamp).toTimeString().slice(0,8) : "Signal lost";
  return heading(n.location,button("select","Only this node",inspect.idx)) +
    menu("alerts",n.alerts[0]?.title || "No active alerts",levelName(state(n))+" · "+time,"",state(n)) +
    menu("raw","All readings",Object.keys(n.readings).length, "readings","reading","pulse") +
    menu("registry","Gas models",Object.keys(catalog.registry).length,inspect.idx,"reading","molecule") +
    menu("raw","All model outputs",Object.keys(n.predictions).length, "predictions","reading","model") +
    (Object.keys(n.extra || {}).length ? menu("raw","Other data",Object.keys(n.extra).length, "extra","reading","list") : "");
}

function rawView() {
  const node = nodes[inspect.idx], source = node[inspect.key] || {};
  const missing = inspect.key === "readings" ? node.missing || [] : [];
  const keys = [...new Set([...missing,...Object.keys(source)])];
  return heading(node.location) + (keys.map(key => {
    const m = measure(node,key), level = missing.includes(key) ? "fault" : m.level;
    return menu("detail",key, [source[key] ?? "—",m.level === "reading" ? "" : labelFor(level)].join(" "),inspect.idx+":"+key,level);
  }).join("") || "<p>No data received.</p>");
}

function registry() {
  const node = nodes[inspect.idx];
  return heading("Gas models · " + nameOf(node)) + Object.entries(catalog.registry).map(([name,key]) => {
    const m = measure(node,key);
    const multi = name === "multi_gas_detector";
    const count = Object.keys(catalog.Models).filter(k=>k.startsWith("multigas_") && valueOf(node,k)!=null).length;
    const result = multi ? count+" / 8 results" : node.failed?.includes(name) ? "Error" :
      m.raw == null ? metadata.installed?.includes(name) ? "No result" : feed ? "No local file" : "No result" : m.text;
    const label = modelNames[name] || m.label;
    return button(multi ? "multi" : "detail",
      `<strong>${esc(label)}<small>${esc(name)}</small></strong><span>${esc(result)}</span>${icon("next")}`,
      inspect.idx+":"+key,"menu "+m.level);
  }).join("");
}

function gasPresence() {
  const node = nodes[inspect.idx];
  return heading(nameOf(node)+" · Gas presence") +
    "<p>Detection alone does not establish a dangerous concentration.</p>" +
    Object.keys(catalog.Models).filter(k=>k.startsWith("multigas_")).map(key=>{
      const m = measure(node,key), prob = valueOf(node,key.slice(9)+"_prob");
      const result = numeric(prob) ? m.text+" · "+(100*prob).toFixed(1)+"%" : m.text;
      return menu("detail",m.label,result,inspect.idx+":"+key,m.level,m.symbol);
    }).join("");
}

function groupList() {
  const keys = keysFor();
  return heading(section, section === "Models" ? button("registry-list","Gas models") : "") +
    Array.from({length:Math.ceil(keys.length/5)},(_,i) => menu("page",keys.slice(5*i,5*i+5).map(k => spec(k)[0]).join(" · "),i+1,i,"reading",tabs[section])).join("") +
    menu("fields","Compare any value","All nodes","","reading","list");
}

function alarms() {
  return heading("All alerts") + (alerts.length ? alerts.map(a => {
    const node = a.node, m = measure(node,a.key), idx = nodes.indexOf(node);
    const label = [node.location, a.last ? "Last reported" : "", a.title].filter(Boolean).join(" · ");
    if (idx < 0) return menu("settings", label, levelName(a.severity), "", a.severity);
    return menu(m.raw == null ? "node" : "detail",label,`${m.raw == null ? "" : m.text + " " + m.unit + " · "}${levelName(a.severity)}`,m.raw == null ? idx : idx+":"+a.key,a.severity);
  }).join("") : "<p>No active alerts reported.</p>") +
    "<p>Follow the mine’s emergency plan. Contact the person in charge using the site’s designated channel.</p>";
}

function safety() {
  const assistant = jetsonMode ? menu("assistant","Jetson AI","Analysis and chat","","reading","model") : "";
  return assistant + `<div class="heading"><h1>Shift checks · ${checked.size} / 3</h1>${button("reset","Reset")}</div>` +
    tasks.map(([symbol,text],i) => button("check",icon(symbol)+`<strong>${text}</strong>`+icon(checked.has(i)?"checked":"box"),i,"menu "+(checked.has(i)?"normal":"reading"))).join("") +
    "<p>Follow the approved site checklist. These reminders cannot authorize entry.</p>";
}

function settings() {
  return heading("Display",document.fullscreenEnabled ? button("full",icon("expand")+(document.fullscreenElement?"Exit full screen":"Full screen")) : "") +
    (!feed ? `<div class="choices">${demoScenes.map((name,i) => button("scene",name,i,i===scene?"chosen":"")).join("")}</div>` :
      jetsonMode ? menu("assistant","Jetson AI","Analysis and chat","","reading","model") :
      `<p>Local feed · ${metadata.inference ? "Gas models enabled" : "Supplied predictions"} · Samples expire after 6 s</p>`) +
    menu("units","Temperature",fahrenheit?"°F":"°C","","reading","thermometer") +
    menu("registry-list","Gas models","By node","","reading","model") +
    "<p>Evaluation only. Use approved instruments and site procedures. This display cannot call for help.</p>";
}

function localVoice() {
  return window.speechSynthesis?.getVoices().find(v => v.localService && v.lang.startsWith("en"));
}

function speak() {
  const voice = localVoice();
  if (!voice) return;
  const brief = alerts.length ? alerts.map(a => {
    const m = measure(a.node,a.key);
    const measurement = numeric(m.value) ? m.text + " " + m.unit.replace("ppm","parts per million") : "";
    return [a.last ? "Last reported" : "",a.severity,a.node.location,a.title,measurement].join(". ");
  }).join(". ") : "No active alerts.";
  const spoken = overlay === "detail" || !overlay && section === "Safety" ?
    brief + ". " + main.innerText : brief;
  const message = new SpeechSynthesisUtterance((feed ? "" : "Simulation. ") + spoken);
  message.voice = voice;
  message.rate = .88;
  speechSynthesis.cancel();
  speechSynthesis.speak(message);
}

const screens = {
  alerts:alarms, settings, summary, fields, nodes:nodeList, node:nodeView, raw:rawView, detail:details, compare:comparison,
  groups:groupList, registry, multi:gasPresence, "registry-list": () => heading("Gas models") +
    nodes.map((n,i) => menu("registry",n.location,"View models",i,state(n))).join("")
};

function draw(reset=false) {
  paintAlarm();
  const active = document.activeElement;
  const focusIndex = [...main.querySelectorAll("button")].indexOf(active);
  const markup = overlay ? screens[overlay]() : section === "Safety" ? safety() : matrix();
  main.className = overlay || section === "Safety" ? "panel" : "";
  // Keep the tapped controls in place as numbers change.
  if (!reset && main.firstElementChild?.classList.contains("matrix")) {
    const temp = document.createElement("template");
    temp.innerHTML = markup;
    const old = main.querySelectorAll("button"), next = temp.content.querySelectorAll("button");
    if (old.length === next.length && [...old].every((b,i)=>b.dataset.key===next[i].dataset.key)) {
      next.forEach((b,i) => {
        if (old[i].innerHTML !== b.innerHTML) old[i].innerHTML = b.innerHTML;
        old[i].className = b.className;
        old[i].setAttribute("aria-label",b.getAttribute("aria-label") || b.textContent);
      });
      return;
    }
  }
  if (reset || main.innerHTML !== markup) main.innerHTML = markup;
  if (reset) main.scrollTop = 0;
  else if (focusIndex >= 0) main.querySelectorAll("button")[focusIndex]?.focus({preventScroll:true});
  document.querySelectorAll("nav button").forEach(b => {
    if (!overlay && b.dataset.key === section) b.setAttribute("aria-current","page");
    else b.removeAttribute("aria-current");
  });
}

// Keep trend values only. Raw vectors, metadata and alarm text can be large.
function trendSample(node) {
  const values = Object.create(null);
  for (const key of Object.keys(specs)) {
    const value = valueOf(node,key);
    if (numeric(value)) values[key] = value;
  }
  return {timestamp:node.timestamp, values};
}

function receive(batch, data={}) {
  metadata = data;
  nodes = batch;
  for (const node of nodes) {
    let samples = histories.get(node.id) || [];
    if (!node.timestamp || node.timestamp - samples.at(-1)?.timestamp >= lifetimeMs) samples = [];
    if (node.timestamp) {
      if (samples.at(-1)?.timestamp === node.timestamp) samples.pop();
      samples.push(trendSample(node));
    }
    histories.set(node.id,samples.slice(-32));
  }
  alerts = nodes.flatMap(node => node.alerts.map(a=>({...a,node})));
  if (["degraded","fault"].includes(data.system?.health) && freshStamp(data.system.timestamp)) {
    const node = {id:"system", name:"System", location:"System", alerts:[]};
    const title = data.system.health === "fault" ? "Controller fault" : "Degraded health";
    alerts.push({key:"health", severity:"fault", title, node});
  }
  alerts.sort(strongest);
  draw();
}

function startDemo() {
  tick = 0;
  const now = Date.now();
  histories.clear();
  for (let i=-31;i<0;i++) for (const node of demoSnapshot(i,now+i*2000)) {
    if (!histories.has(node.id)) histories.set(node.id,[]);
    histories.get(node.id).push(trendSample(node));
  }
  receive(demoSnapshot(0,now));
}

function clearOverlay() {
  overlay = "";
  inspect = null;
  stack.length = 0;
}

document.addEventListener("click",async e => {
  const target = e.target.closest("button");
  if (!target) return;
  const {action,key} = target.dataset;
  if (!action) return;
  if (action === "assistant") return window.jetsonPanel.open();
  if (action === "speak") return speak();
  window.speechSynthesis?.cancel();
  if (action === "back") {
    ({overlay,inspect} = stack.pop() || {overlay:"",inspect:null});
  } else if (action === "home" || action === "block" || action === "select" || action === "tab") {
    clearOverlay();
    section = action === "tab" ? key : "Overview";
    page = 0;
    if (action !== "tab") {
      focus = action === "select" ? nodes[+key].id : null;
      block = action === "block" ? +key : 0;
    }
  } else if (action === "next-block") {
    block = (block+1)%Math.ceil(nodes.length/3);
  } else if (action === "page") {
    page = +key;
    clearOverlay();
  } else if (["prev","next"].includes(action)) {
    const pages = Math.ceil(keysFor().length/5);
    page = (page+pages+(action==="next"?1:-1)) % pages;
  } else if (action === "units") fahrenheit = !fahrenheit;
  else if (action === "reset") checked.clear();
  else if (action === "check") {
    if (checked.has(+key)) checked.delete(+key);
    else checked.add(+key);
  } else if (action === "scene" && !feed) {
    scene = +key;
    clearOverlay();
    focus = null;
    section = "Overview";
    page = block = 0;
    startDemo();
  } else if (action === "full") {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch { return; }
  } else if (Object.hasOwn(screens,action)) {
    if (overlay !== action) stack.push({overlay,inspect});
    if (action === "detail") {
      const pos = key.indexOf(":");
      inspect = {idx:+key.slice(0,pos),key:key.slice(pos+1)};
    } else if (action === "node" || action === "registry") inspect = {idx:+key};
    else if (action === "raw" || action === "compare") inspect = {...inspect,key};
    overlay = action;
  }
  draw(true);
});

$("nav").innerHTML = Object.entries(tabs).map(([name,symbol]) => button("tab",icon(symbol)+name,name)).join("");
$("#settings").innerHTML = icon("settings");
$("#listen").innerHTML = icon("sound")+"Listen";
function updateVoice() { $("#listen").hidden = !localVoice(); }
window.speechSynthesis?.addEventListener("voiceschanged",updateVoice);
updateVoice();
const clock = () => { $("#clock").textContent = new Date().toTimeString().slice(0,8); };
clock();
setInterval(clock,1000);
if (feed) startFeed(receive);
else {
  startDemo();
  setInterval(() => receive(demoSnapshot(++tick,Date.now())),2000);
}
