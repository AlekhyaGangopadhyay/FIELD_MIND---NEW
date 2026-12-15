"use strict";

const $ = id => document.getElementById(id);
const core = ["MQ4_CH4_ppm", "MQ7_CO_ppm", "O2_pct", "temp", "air_velocity_mps"];
const specs = {...catalog.Gases, ...catalog.Mine, ...catalog.Models};
const statuses = {critical:"Critical", danger:"Danger", warning:"Caution", review:"Check", fault:"Fault", normal:"No alarms"};
const channelNames = {MQ4_CH4_ppm:"CH₄", MQ7_CO_ppm:"CO", O2_pct:"O₂"};
const checks = ["Locate escape routes and meeting point", "Check protective gear and self-rescuer", "Check contact with the person in charge"];
const completed = new Set(), acknowledged = new Set(), historyByNode = new Map();
const stack = [];
let nodes = [], alarms = [], system = {}, view = {name:"home"}, minutes = 15, fahrenheit = false;
let locked = false, tick = 0, request = null, pending = false, encoder = false;
const esc = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const title = key => Object.hasOwn(specs,key) ? specs[key][0] : key.replaceAll("_"," ");
const unit = key => key === "temp" && fahrenheit ? "°F" : specs[key]?.[1] || "";
const numeric = n => typeof n === "number" && Number.isFinite(n);
const shortName = n => n.name.replace(n.tunnel + "_","").replace(/^NODE_(\d+)$/i,"Node $1");
const nodeName = n => nodes.some(x => x !== n && shortName(x) === shortName(n)) ? n.location : shortName(n);
const alarmID = (n,a) => JSON.stringify([n.id,a.key,a.title,a.severity,a.last || false]);
const status = n => n.alerts[0]?.severity || "normal";
const read = (node,key) => {
  if (!node?.timestamp) return null;
  for (const source of [node.readings,node.predictions,node.extra]) {
    if (source && Object.hasOwn(source,key)) return source[key];
  }
  return null;
};
function measurement(n,key) {
  const value = read(n,key);
  const alarm = n.alerts.find(a=>a.key===key);
  const kind = unit(key);
  const flag = ["flag","level","presence"].includes(kind);
  let level = alarm?.severity || (n.missing?.includes(key) ? "fault" : "");
  let text = "—";
  if (value != null) {
    if (kind === "level" && [0,1,2].includes(value)) {
      level ||= ["","warning","critical"][value];
      text = ["Normal","Caution","Critical"][value];
    } else if (kind === "flag" || kind === "presence") {
      text = [1,true,"1","true"].includes(value) ? (kind === "flag" ? "Yes" : "Detected") : "No";
    } else if (numeric(value)) {
      const converted = key === "temp" && fahrenheit ? value * 1.8 + 32 : value;
      const decimals = {MQ4_CH4_ppm:0, MQ7_CO_ppm:1, O2_pct:1, temp:1, air_velocity_mps:2}[key];
      text = decimals == null ? String(Number(converted.toPrecision(5))) :
        formatNumber(converted,decimals,true);
      if (converted && Number(text) === 0) text = converted.toExponential(1);
    } else text = String(value);
  }
  return {key,text,level,value,unit:flag ? "" : kind};
}

// Pick one actual sensor per channel. Never average an alarm across locations.
function representative(key) {
  const order = ["O2_pct","air_velocity_mps","min_distance","velocity"].includes(key) ? 1 : -1;
  const score = n => priority.indexOf(n.alerts.find(a=>a.key===key)?.severity || "normal");
  return nodes.filter(n=>numeric(read(n,key))).sort((a,b)=>
    score(a)-score(b) || order*(read(a,key)-read(b,key)))[0] || nodes[0];
}

// One point per 10 seconds for 30 minutes. Break the line whenever the source drops out.
function remember(n) {
  if (!n.timestamp) return;
  const samples = historyByNode.get(n.id) || [];
  const last = samples.at(-1);
  if (last && n.timestamp < last.time) return;
  const sample = {time:n.timestamp,values:{}, gap:!!last && n.timestamp-last.time>=lifetimeMs};
  for (const key of Object.keys(specs)) {
    const value = read(n,key);
    if (numeric(value)) sample.values[key] = value;
  }
  if (last && Math.floor(n.timestamp/10000) === Math.floor(last.time/10000)) {
    sample.gap ||= last.gap;
    samples.pop();
  }
  if (last?.breakAfter) sample.gap=true;
  samples.push(sample);
  while (samples[0].time < n.timestamp-1800000) samples.shift();
  historyByNode.set(n.id,samples);
}

function trace(n,key,large=false) {
  if (!n.timestamp || !numeric(read(n,key))) return "";
  const first = n.timestamp - minutes*60000;
  const samples = (historyByNode.get(n.id) || []).filter(s=>s.time>=first);
  const values = samples.map(s=>s.values[key]).filter(numeric);
  if (values.length<2) return '<small class="waiting">Collecting</small>';
  const low = Math.min(...values), high = Math.max(...values);
  let path = "", move = true;
  for (const s of samples) {
    const v = s.values[key];
    if (!numeric(v)) { move = true; continue; }
    const x = 2 + 96 * (s.time-first)/(minutes*60000);
    const y = high === low ? 50 : 84 - 68*(v-low)/(high-low);
    path += (move || s.gap ? "M" : "L") + x.toFixed(2) + "," + y.toFixed(1);
    move = false;
  }
  const format = v => Number((key==="temp" && fahrenheit ? v*1.8+32 : v).toPrecision(5));
  return `<svg class="trace" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
    <path d="${path}" vector-effect="non-scaling-stroke" stroke="currentColor" stroke-linejoin="round" fill="none"/></svg>` +
    (large ? `<small>${minutes} min · Min ${format(low)} · Max ${format(high)}</small>` : "");
}

function header() {
  const online = nodes.filter(n=>n.timestamp).length;
  const fresh = freshStamp(system.timestamp);
  const {battery_pct:b,mesh_pct:mesh,lora_rssi_dbm:rssi,health} = fresh ? system : {};
  $("mode").textContent = jetsonMode ? "JETSON" : feed ? "FEED" : "DEMO";
  const fault = online !== nodes.length || alarms.some(a=>a.severity==="fault") || health==="fault" || health==="degraded";
  $("health").className = fault ? "fault" : "";
  $("health").innerHTML = icon(fault ? "fault" : "pulse") + (health==="fault" ? "System fault" : health==="degraded" ? "Degraded" :
    `${online}/${nodes.length} ${fault ? "check" : "online"}`);
  $("battery").innerHTML = `<i class="battery"><i style="width:${numeric(b) ? b : 0}%"></i></i>${numeric(b)?Math.round(b)+"%":"—"}`;
  $("signal").innerHTML = icon("link") + (numeric(rssi) ? `LoRa ${Math.round(rssi)} dBm` : numeric(mesh) ? `Mesh ${Math.round(mesh)}%` : "Link —");
  $("time").textContent = new Date().toTimeString().slice(0,8);
}

function paintAlarm() {
  const a = alarms.find(item=>item.severity===alarms[0].severity && !acknowledged.has(item.id)) || alarms[0];
  const level = a?.severity || "normal";
  const m = a && measurement(a.node,a.key);
  const value = m && m.value != null && numeric(m.value) ? `<b>${esc(m.text)} ${esc(m.unit)}</b>` : "";
  const unacked = alarms.filter(x=>!acknowledged.has(x.id)).length;
  $("banner").className = level + (a && acknowledged.has(a.id) ? " seen" : "");
  $("severity").innerHTML = icon(level) + statuses[level];
  $("cause").innerHTML = a ? `<strong>${esc(nodeName(a.node))}</strong><span>${a.last ? "Last reported · " : ""}${esc(a.title)}</span>${value}` : "Monitoring all nodes";
  $("notice").textContent = request?.action==="sos" ? (feed ? "SOS · "+request.status : "SOS · TEST") :
    locked ? "LOCKED" : unacked ? unacked + (unacked===1 ? " new alarm" : " new alarms") : a ? "Acknowledged" : minutes+" min trends";
  const spoken = alarms.map(x=>[x.severity,x.node.location,x.last?"last reported":"",x.title].join(" ")).join(". ");
  if ($("announce").textContent!==spoken) {
    $("announce").textContent=spoken;
    if (a?.severity==="critical") window.speechSynthesis?.cancel();
  }
}

const btn = (action,body,arg="",cls="",disabled=false) =>
  `<button type="button" data-action="${action}" data-arg="${esc(arg)}" class="${cls}" ${disabled?"disabled":""}>${body}</button>`;
const tile = (action,label,symbol,arg="",sub="",cls="",disabled=false) =>
  btn(action,`${icon(symbol)}<span>${esc(label)}</span>${sub?`<small>${esc(sub)}</small>`:""}`,arg,"tile "+cls,disabled);
const textPanel = (heading,body) => `<section class="message"><h2>${esc(heading)}</h2><p>${esc(body)}</p></section>`;

function metricTile(n,key,action="detail",arg=key,compare=false) {
  const m = measurement(n,key);
  const name = compare ? nodeName(n) : title(key);
  const source = compare ? title(key) : nodeName(n);
  const label = m.level ? statuses[m.level] : m.value == null ? "No data" : "";
  const graph = !["level","presence","flag"].includes(unit(key)) && numeric(m.value) ? trace(n,key) : "";
  const symbol = m.level || specs[key]?.[2] || "pulse";
  return btn(action,`<span class="name">${icon(symbol)}${esc(name)}<small>${esc(channelNames[key] || "")}</small></span>
    <span class="measure"><b class="${m.text.length>6?"compact":""}">${esc(m.text)}</b><span>${esc(m.unit)}</span>${graph}</span>
    <span class="meta"><span>${esc(source)}</span><span>${esc(label || (graph ? minutes+" min" : ""))}</span></span>`,
    arg,"metric "+m.level);
}

function overview() {
  const rows = core.map(key=>metricTile(representative(key),key)).join("");
  const list = [...nodes].sort((a,b)=>priority.indexOf(status(a))-priority.indexOf(status(b)));
  const lines = list.slice(0,3).map(n=>`<span class="node-line ${status(n)}">${icon(status(n))}<span>${esc(nodeName(n))}</span>
    <b>${!n.timestamp ? "Offline" : statuses[status(n)]}</b></span>`).join("");
  return rows + btn("nodes",`<span class="name">${icon("nodes")}All nodes (${nodes.length})${icon("next")}</span>${lines}`,"","node-list");
}

function page(items, render, label) {
  if (!items.length) return textPanel(label, "No data available.");
  if (items.length <= 6) return items.map(render).join("");
  const total = Math.ceil(items.length/4);
  const pos = Math.min(view.page || 0,total-1);
  const group = items.slice(4*pos,4*pos+4).map((item,i)=>render(item,i+4*pos));
  return group.join("") + tile("page","Previous","left",pos-1, label+" "+(pos+1)+"/"+total,"prev",!pos) +
    tile("page","Next","next",pos+1,label+" "+(pos+1)+"/"+total,"next",pos+1===total);
}

function nodeSelector(calibrate=false) {
  return page(nodes,(n,i)=>tile(calibrate?"cal-node":"node",nodeName(n),status(n),i,
    calibrate ? (n.timestamp ? "Choose sensor" : "Offline") : (n.alerts[0]?.title || n.tunnel),
    status(n),calibrate && !n.timestamp),"Nodes");
}

function nodeMenu(n) {
  return tile("group","Core readings","monitor","Core",n.location) +
    tile("group","Gases","molecule","Gases",n.location) +
    tile("group","Environment","mine","Mine",n.location) +
    tile("group","Models","model","Models",n.location) +
    tile("group","All inputs","list","Raw",n.location) +
    tile("group","Gas registry","model","Registry",n.location);
}

function group(n) {
  const group = view.group;
  const keys = group==="Core" ? core : group==="Raw" ? [...new Set([...Object.keys(n.readings),...Object.keys(n.predictions),...Object.keys(n.extra||{})])] :
    group==="Registry" ? Object.keys(catalog.registry) : group==="Presence" ?
    Object.keys(catalog.Models).filter(key=>key.startsWith("multigas_")) : Object.keys(catalog[group]);
  return page(keys,key=>{
    if (group==="Registry") {
      const output = catalog.registry[key], m = measurement(n,output);
      if (key==="multi_gas_detector") return tile("group","Eight-gas detector","molecule","Presence",n.location);
      return tile("detail",key,"model",output,m.value==null ? "No result" : m.text,m.level);
    }
    return metricTile(n,key);
  },group);
}

function details(n) {
  const key=view.key, m=measurement(n,key);
  const rule = specs[key]?.[3];
  const grade = m.level ? statuses[m.level] : m.value==null ? "Missing" :
    rule ? "No alarm" : n.rated?.includes(key) ? "Source assessed" : "Reading only";
  return `<section class="plot ${m.level}"><div class="name">${esc(n.location)} · ${esc(title(key))}</div>
    <div class="measure"><b>${esc(m.text)}</b>${esc(m.unit)}<span>${grade}</span></div>
    ${trace(n,key,true)}
    <p>${rule ? esc(rule+" "+specs[key][1]) : esc(key)}</p></section>` +
    tile("compare","All nodes","nodes","",title(key)) + tile("window","Set "+(minutes===15?30:15)+" min","timer","","Trend window");
}

function alarmList() {
  if (!alarms.length) return textPanel("No active alarms","New alarms will appear here.");
  return page(alarms,a=>tile("review",a.node.location,a.severity,a.id,
    (a.last?"Last · ":"")+a.title+" · "+(acknowledged.has(a.id)?"Acknowledged":statuses[a.severity]),a.severity),"Alarms");
}

function reviewAlarm() {
  const a=alarms.find(a=>a.id===view.id);
  if (!a) return textPanel("Alarm changed","Return to the alarm list and check the latest state.") + tile("alarms","Alarm list","alerts");
  const m=measurement(a.node,a.key);
  const seen=acknowledged.has(a.id);
  return textPanel(a.node.location+" · "+statuses[a.severity],
    (a.last?"Last reported · ":"")+a.title+" "+m.text+" "+m.unit+". Acknowledgement records local review. It does not clear the condition.") +
    tile("ack",seen?"Acknowledged":"Acknowledge","ack",a.id,"This alarm only",a.severity,seen) +
    tile("alarms","All alarms","alerts");
}

function menu() {
  return tile("nodes","All nodes","nodes","",nodes.length+" known") +
    tile("browse","Compare","list","","All channels") +
    tile("alarms","Alarms","alerts","",alarms.length+" active") +
    tile("safety","Shift checks","safety","",completed.size+" of 3") +
    (jetsonMode ? tile("assistant","Jetson AI","model","","Analysis and chat") :
      tile("speak","Listen","sound","",voice()?"Local English":"No local voice","",!voice())) +
    tile("settings","Display","settings","",feed?"Local feed":"Simulator");
}

function settings() {
  return tile("full",document.fullscreenElement?"Exit full screen":"Full screen","expand","","","","fullscreenEnabled" in document && !document.fullscreenEnabled) +
    tile("window","Trends","timer","",minutes+" minutes") +
    tile("units","Temperature","thermometer","",fahrenheit?"°F":"°C") +
    tile("keys","Hardware keys","settings","","F1–F6 and encoder") +
    (jetsonMode ? tile("speak","Listen","sound","",voice()?"Local English":"No local voice","",!voice()) :
      tile("results","Last request","list","",request?.status || "None")) +
    (feed ? tile("health","System","pulse","","Local connection") : tile("scenes","Demo scenarios","monitor","",demoScenes[scene]));
}

function commandView(action,n) {
  const sos=action==="sos";
  const destination=sos ? "SOS beacon" : "Calibration · "+n.location+" · "+title(view.key);
  const available=!feed || controls;
  const message=!feed ? "Demo only. No request leaves this screen." : !available ?
    "Controller unavailable. Nothing will be sent. Use the approved site procedure." :
    sos ? "Queue a beacon request for the site controller. Delivery requires confirmation." :
    "Request calibration from the site controller. Sensor settings remain under controller supervision.";
  return textPanel(destination,message) + tile("send",feed?"Request":"Simulate",sos?"sos":"calibrate",action,
    sos?"SOS beacon":"Calibration","",!available || pending || (!sos && !numeric(read(n,view.key)))) +
    tile("back","Cancel","close");
}

function results() {
  if (!request) return textPanel("No requests","There is no request in this session.");
  return textPanel(request.label,request.status+" · "+request.message)+tile("home","Overview","home")+
    (feed && request.id ? tile("refresh","Check status","pulse") : tile("back","Back","back"));
}

function panel() {
  const n=nodes.find(n=>n.id===view.node);
  if (view.node!=null && !n) return textPanel("Node changed","Return to the overview.");
  switch(view.name) {
    case "home": return overview();
    case "menu": return menu();
    case "nodes": return nodeSelector();
    case "node": return nodeMenu(n);
    case "browse": {
      const keys=[...new Set([...Object.keys(specs),...nodes.flatMap(n=>[...Object.keys(n.readings),...Object.keys(n.predictions),...Object.keys(n.extra||{})])])];
      return page(keys,k=>tile("compare",title(k),specs[k]?.[2]||"list",k,"All nodes"),"Channels");
    }
    case "compare": return page(nodes,(item,i)=>metricTile(item,view.key,"reading",i,true),"Nodes");
    case "group": return group(n);
    case "detail": return details(n);
    case "alarms": return alarmList();
    case "review": return reviewAlarm();
    case "safety": return checks.map((label,i)=>tile("check",label,completed.has(String(i))?"checked":"box",i)).join("") +
      tile("reset","Reset checks","close") + textPanel("Shift reminders","Use the site checklist. These checks cannot authorize entry.");
    case "settings": return settings();
    case "keys": return textPanel("Physical controls","F1–F6 match the dock from left to right. Turn the encoder or use arrow keys to move. Push or press Enter to select. Escape returns.");
    case "health": return textPanel("Local feed",nodes.filter(n=>n.timestamp).length+" nodes reporting. "+(controls?"Controller queue enabled.":"No command queue.")+" Use approved instruments.");
    case "scenes": return demoScenes.map((s,i)=>tile("scene",s,["critical","warning","normal","fault","danger"][i],i,"Simulation")).join("");
    case "calibrate": return nodeSelector(true);
    case "sensors": return page([...new Set([...core,...Object.keys(catalog.Gases),"humidity","PM25_Dust_ugm3","vibration_pulses","ultrasonic_distance","min_distance"])].filter(k=>numeric(read(n,k))),
      key=>tile("cal-confirm",title(key),specs[key][2],key,nodeName(n)),"Sensors");
    case "cal-confirm": return commandView("calibrate",n);
    case "sos": return commandView("sos");
    case "results": return results();
    case "unlock": return textPanel("Screen locked","Confirm to restore touch and hardware controls.") +
      tile("unlock-now","Unlock","unlock")+tile("home","Cancel","close");
    default: return overview();
  }
}

let controls=false;
const dock = $("dock"), content = $("content");

function dockKeys() {
  const back = stack.length>0;
  const count = alarms.filter(a=>!acknowledged.has(a.id)).length;
  const keys = [
    [back?"back":"home",back?"Back":"Home",back?"back":"home"],
    ["menu","Menu","monitor"],
    ["alarms", count?"Acknowledge":"Alarms",count?"ack":"alerts"],
    ["sos","SOS","sos"],
    ["calibrate","Calibrate","calibrate"],
    [locked?"unlock":"lock",locked?"Unlock":"Lock",locked?"unlock":"lock"]
  ];
  return keys.map(([action,label,symbol],i)=>{
    const level = i===2 && alarms.length ? alarms[0].severity : "";
    const block = locked && !["sos","unlock"].includes(action);
    return btn(action,`<small>F${i+1}</small>${icon(symbol)}<span>${label}</span>`,"",
      level+(view.name===action ? " selected":""),block);
  }).join("");
}

// Retain button elements across data updates so an encoder or touch does not lose its target.
const lastMarkup = new WeakMap();
function update(root,html) {
  if (lastMarkup.get(root) === html) return;
  lastMarkup.set(root,html);
  const template=document.createElement("template");
  template.innerHTML=html;
  const old=[...root.children], next=[...template.content.children];
  if (old.length!==next.length || old.some((el,i)=>el.tagName!==next[i].tagName ||
      el.dataset.action!==next[i].dataset.action || el.dataset.arg!==next[i].dataset.arg)) {
    root.replaceChildren(template.content);
    return;
  }
  next.forEach((item,i)=>{
    const el=old[i];
    if (el.className!==item.className) el.className=item.className;
    if (el.innerHTML!==item.innerHTML) el.innerHTML=item.innerHTML;
    if (el.disabled!==item.disabled) el.disabled=item.disabled;
  });
}

function draw() {
  header();
  paintAlarm();
  update(content,panel());
  update(dock,dockKeys());
  content.inert = locked && !["sos","unlock","results"].includes(view.name);
  content.setAttribute("aria-label",view.name);
}

function receive(batch,data={}) {
  nodes=batch;
  system=data.system || {};
  controls=document.documentElement.hasAttribute("data-commands") || !!data.controls;
  for (const n of nodes) {
    if (n.timestamp) remember(n);
    else {
      const last=historyByNode.get(n.id)?.at(-1);
      if (last) last.breakAfter=true;
    }
  }
  alarms=nodes.flatMap(n=>n.alerts.map(a=>({...a,node:n,id:alarmID(n,a)}))).sort(strongest);
  if (["degraded","fault"].includes(system.health) && freshStamp(system.timestamp)) {
    const node={id:"system",name:"System",location:"System",alerts:[]};
    const a={key:"health",title:system.health==="fault"?"Controller fault":"Degraded health",severity:"fault"};
    alarms.push({...a,node,id:alarmID(node,a)});
    alarms.sort(strongest);
  }
  for (const id of acknowledged) if (!alarms.some(a=>a.id===id)) acknowledged.delete(id);
  draw();
}

function demoUpdate() {
  const now=Date.now();
  receive(demoSnapshot(tick++,now),{system:{timestamp:now,health:"ok",battery_pct:86,lora_rssi_dbm:-76}});
}

function startDemo() {
  acknowledged.clear();
  historyByNode.clear();
  tick=0;
  const now=Date.now();
  for (let i=-900;i<0;i+=2) demoSnapshot(i,now+i*2000).forEach(remember);
  demoUpdate();
}

function voice() {
  return window.speechSynthesis?.getVoices().find(v=>v.localService && v.lang.startsWith("en"));
}

function speak() {
  const local=voice();
  if (!local) return;
  const words=alarms.map(a=>{
    const m=measurement(a.node,a.key);
    return [a.last?"Last reported":"",a.severity,a.node.location,a.title,m.text,m.unit].join(" ");
  });
  const speech=new SpeechSynthesisUtterance((feed?"":"Simulation. ")+(words.join(". ") || "No active alarms."));
  speech.voice=local;
  speech.rate=.87;
  speechSynthesis.speak(speech);
}

function go(name,params={}) {
  if (view.name!==name || name==="group") stack.push(view);
  view={name,...params};
}
function home() {
  stack.length=0;
  view={name:"home"};
}

async function submit(action) {
  if (pending || (feed && !controls)) return;
  const label=action==="sos" ? "SOS beacon" : title(view.key)+" · "+nodes.find(n=>n.id===view.node).location;
  const body={action,node:view.node,key:view.key};
  request={label,action,status:feed?"Pending":"Demo",message:feed?"Confirmation pending.":"Simulation only. No hardware action or message was sent."};
  if (action==="sos" && !feed) request.message="Simulated SOS beacon activated. No distress call was sent.";
  if (action==="calibrate" && !feed) request.message="Calibration request simulated. No sensor settings changed.";
  home();
  go("results");
  draw();
  if (!feed) return;
  pending=true;
  try {
    const response=await fetch("/commands",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body),signal:AbortSignal.timeout(3000)});
    if (response.status!==202) throw Error();
    request.id=(await response.json()).id;
    request.status="Queued";
    request.message="Waiting for the site controller. Delivery is unconfirmed.";
  } catch {
    request.status="Unconfirmed";
    request.message="No confirmation. Use the approved site procedure.";
  } finally { pending=false; draw(); }
}

async function refresh() {
  const prior=request;
  if (!feed || !prior?.id || prior.checking) return;
  prior.checking=true;
  const before=prior.status;
  try {
    const response=await fetch("/commands/"+prior.id,{cache:"no-store",signal:AbortSignal.timeout(2500)});
    const result=await response.json();
    if (!response.ok || result.id!==prior.id) throw Error();
    const states={failed:["Failed","Controller reported failure."],delivered:["Delivered","Controller confirmed delivery."],
      completed:["Completed","Controller confirmed completion."]};
    if (states[result.status]) {
      [prior.status,prior.message]=states[result.status];
      prior.done=true;
    }
  } catch {
    if (!prior.done) {
      prior.status="Unconfirmed";
      prior.message="No controller confirmation. Use the approved site procedure.";
    }
  }
  prior.checking=false;
  if (prior.status!==before) draw();
}

function buttons() {
  return [...document.querySelectorAll("button:not(:disabled)")].filter(b=>!b.closest("[inert]"));
}
document.addEventListener("pointerdown",()=>{encoder=false;});
document.addEventListener("keydown",e=>{
  const key=e.key;
  if (e.target.closest?.("#jetson-panel") && !/^F[1-6]$/.test(key)) return;
  if (e.altKey || e.metaKey || e.ctrlKey) return;
  const shortcut=/^F[1-6]$/.test(key);
  if (!shortcut && !["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Enter"," ","Escape"].includes(key)) return;
  e.preventDefault();
  if (e.repeat && !key.startsWith("Arrow")) return;
  encoder=true;
  if (shortcut) return dock.children[Number(key.slice(1))-1]?.click();
  if (key==="Escape") return (locked ? dock.lastElementChild : dock.firstElementChild).click();
  const options=buttons(), pos=options.indexOf(document.activeElement);
  if (key==="Enter" || key===" ") {
    if (pos>=0) options[pos].click();
    else options[0]?.focus();
    return;
  }
  const direction=key==="ArrowLeft" || key==="ArrowUp" ? -1 : 1;
  options[pos<0?0:(pos+direction+options.length)%options.length]?.focus();
});

document.addEventListener("click",async event=>{
  const b=event.target.closest("button");
  if (!b || b.disabled || b.closest("[inert]")) return;
  const {action,arg}=b.dataset;
  if (!action) return;
  window.speechSynthesis?.cancel();
  switch(action) {
    case "assistant": window.jetsonPanel.open(); return;
    case "home": home(); break;
    case "back": view=stack.pop() || {name:"home"}; break;
    case "page": view.page=+arg; break;
    case "node": go("node",{node:nodes[+arg].id}); break;
    case "group": go("group",{node:view.node,group:arg}); break;
    case "detail": go("detail",{node:view.node ?? representative(arg).id,key:arg}); break;
    case "compare": go("compare",{key:arg || view.key}); break;
    case "reading": go("detail",{node:nodes[+arg].id,key:view.key}); break;
    case "review": go("review",{id:arg}); break;
    case "ack":
      if (alarms.some(a=>a.id===arg)) acknowledged.add(arg);
      home();
      break;
    case "scene":
      if (!feed) {scene=+arg;request=null;home();startDemo();}
      break;
    case "units": fahrenheit=!fahrenheit; break;
    case "window": minutes=minutes===15?30:15; break;
    case "check": if (completed.has(arg)) completed.delete(arg); else completed.add(arg); break;
    case "reset": completed.clear(); break;
    case "cal-node": go("sensors",{node:nodes[+arg].id}); break;
    case "cal-confirm": go(action,{node:view.node,key:arg}); break;
    case "send": await submit(arg); break;
    case "refresh": await refresh(); break;
    case "speak": speak(); break;
    case "lock": locked=true; home(); break;
    case "unlock-now": locked=false;home();break;
    case "full":
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
      } catch { return; }
      break;
    default: go(action);
  }
  draw();
  if (encoder) {
    const options=buttons();
    const safe=options.find(item=>item.dataset.action==="back");
    (["sos","cal-confirm","unlock"].includes(view.name) ? safe : options[0])?.focus();
  }
});

setInterval(()=>{
  $("time").textContent = new Date().toTimeString().slice(0,8);
  if (request?.id && !request.done && !pending) refresh();
},1000);
if (feed) startFeed(receive);
else { startDemo();setInterval(demoUpdate,2000); }

