"use strict";

// Jetson mode only. Keep the alarm banner and hardware dock available during chat.
(() => {
  const main = document.querySelector("main");
  const panel = document.createElement("div");
  panel.id = "jetson-panel";
  panel.hidden = true;
  panel.innerHTML = `
    <div class="ai-tabs">
      <button type="button" data-tab="summary">Assessment</button>
      <button type="button" data-tab="models">Predictions</button>
      <button type="button" data-tab="answer">Ask Jetson</button>
      <button type="button" id="ai-close">Close</button>
    </div>
    <div id="ai-state" role="status"></div>
    <div id="ai-text" tabindex="0"></div>
    <form hidden>
      <input aria-label="Question for Jetson" maxlength="360" required autocomplete="off" placeholder="Ask about these readings">
      <button type="submit">Send</button>
    </form>`;
  main.after(panel);
  const form = panel.querySelector("form"), input = form.querySelector("input");
  const send = form.querySelector("button"), status = panel.querySelector("#ai-state");
  const output = panel.querySelector("#ai-text");
  const tabs = [...panel.querySelectorAll("[data-tab]")];
  let page = "summary", batch = [], data = {}, sending = false, message = "";
  const time = ms => new Date(ms).toLocaleTimeString();
  const modelLabels = {...catalog.Gases, ...catalog.Mine, ...catalog.Models,
    co2_environment_anomaly:["Air anomaly with CO2","flag"]};
  function predictions() {
    const lines = [];
    for (const node of batch) {
      lines.push(node.location + "   /   " + (node.timestamp ? time(node.timestamp) : "Offline"));
      if (!node.timestamp) continue;
      if (node.disagreements?.length) lines.push("Rule and model differ: " + node.disagreements.join(", "));
      if (node.failed?.length) lines.push("Failed: " + node.failed.join(", "));
      if (node.missing?.length) lines.push("Missing: " + node.missing.join(", "));
      lines.push("Ran: " + (node.ran?.join(", ") || "No complete inputs"));
      const items = {...node.predictions};
      for (const key of ["predicted_ppv","velocity","acceleration","humidex","steering_decision"]) {
        if (node.readings[key] != null) items[key] = node.readings[key];
      }
      for (const [key,value] of Object.entries(items)) {
        const [label, unit] = modelLabels[key] || [key, ""];
        const formatted = unit === "level" ? ["Normal","Warning","Critical"][value] :
          unit === "flag" ? (value ? "Yes" : "No") :
          unit === "presence" ? (value ? "Detected" : "Absent") :
          typeof value === "number" ? Number(value.toPrecision(5)) + " " + unit : value;
        lines.push(label + "   " + (formatted ?? "Unavailable"));
      }
      lines.push("");
    }
    return lines.join("\n");
  }
  function draw() {
    if (panel.hidden) return;
    const ai = data.assistant || {};
    const live = batch.some(n=>freshStamp(n.timestamp));
    const entry = ai[page];
    const states = {waiting:"Waiting for data", loading:"Loading GGUF", generating:"Analyzing",
      ready:"GGUF ready", test:"Test assistant", unavailable:"GGUF unavailable", expired:"Sample expired"};
    const current = entry && freshStamp(entry.timestamp) &&
      entry.samples.length === batch.filter(n=>freshStamp(n.timestamp)).length &&
      entry.samples.every(([id,stamp])=>batch.some(n=>n.id===id && n.timestamp===stamp));
    const stamp = entry ? (current ? "Sample " : "Historical sample ") + time(entry.timestamp) : "";
    status.textContent = !live ? "No current Jetson telemetry" : message ||
      ["Jetson", states[ai.state], stamp].filter(Boolean).join("  /  ");
    let text = "";
    if (!live) text = "Waiting for fresh readings. Previous answers are hidden.";
    else if (page === "models") text = predictions();
    else if (page === "answer" && (sending || ai.asking || message.startsWith("Question queued"))) {
      text = "Waiting for the Jetson response...";
    }
    else if (entry) text = (page === "answer" ? entry.question + "\n\n" : "") + entry.text;
    else if (ai.state === "unavailable") text = "No GGUF response. Sensor models and alarm checks continue.";
    else if (page === "answer" && !ai.asking) text = "Ask a question about the latest readings or model predictions.";
    else text = "Waiting for the Jetson response…";
    if (output.textContent !== text) output.textContent = text;
    form.hidden = page !== "answer";
    send.disabled = !live || sending || !!ai.asking;
    send.textContent = sending || ai.asking ? "Pending" : "Send";
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.tab===page));
  }
  function close() {
    panel.hidden = true;
    main.style.visibility = "";
    main.inert = false;
  }
  function open() {
    main.style.visibility = "hidden";
    main.inert = true;
    panel.hidden = false;
    draw();
    output.focus();
  }
  panel.querySelector("#ai-close").onclick = close;
  for (const tab of tabs) tab.onclick = () => {
    page = tab.dataset.tab;
    message = "";
    draw();
    output.scrollTop = 0;
    if (!form.hidden) input.focus();
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || send.disabled) return;
    sending = true;
    message = "";
    draw();
    try {
      const response = await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({question}),signal:AbortSignal.timeout(3000)});
      if (response.status !== 202) throw Error();
      input.value = "";
      message = "Question queued on Jetson";
    } catch {
      message = "Question unconfirmed. Check the feed and retry.";
    } finally {
      sending = false;
      draw();
    }
  };
  document.addEventListener("click", e=>{
    if (!panel.hidden && !panel.contains(e.target) && e.target.closest("button")) close();
  },true);
  document.addEventListener("keydown",e=>{
    if (panel.hidden) return;
    if (e.key==="Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    } else if (/^F[1-6]$/.test(e.key)) close();
  },true);
  window.jetsonPanel = {open,update(nodes,frame) {
    batch = nodes;
    data = frame;
    if (message.startsWith("Question queued")) message = "";
    draw();
  }};
})();
