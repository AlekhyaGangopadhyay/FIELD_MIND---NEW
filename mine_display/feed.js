"use strict";

const jetsonMode = document.documentElement.hasAttribute("data-jetson");
let lifetimeMs = 6000;
const feed = document.documentElement.dataset.feed;
const priority = ["critical", "danger", "fault", "warning", "review", "normal"];
const strongest = (a, b) => priority.indexOf(a.severity) - priority.indexOf(b.severity) ||
  Number(!!a.last) - Number(!!b.last);

// Reuse number formatters across tiles and samples on small CPUs.
const formats = new Map();
function formatNumber(value, digits, fixed=false) {
  const key = digits + ":" + fixed;
  if (!formats.has(key)) formats.set(key, new Intl.NumberFormat("en-US", {
    minimumFractionDigits:fixed ? digits : 0, maximumFractionDigits:digits
  }));
  return formats.get(key).format(value);
}

function lost(node) {
  const reported = (node.alerts || []).filter(a => a.key !== "connection").map(a => ({...a, last: true}));
  return {
    id: node.id, name: node.name, tunnel: node.tunnel, location: node.location,
    lastStamp: node.lastStamp,
    timestamp: null, readings: {}, predictions: {},
    alerts: [...reported, {key:"connection", title:"Signal lost", severity:"fault"}].sort(strongest)
  };
}

function freshStamp(stamp) {
  const age = Date.now() - stamp;
  return Number.isFinite(stamp) && age >= 0 && age < lifetimeMs;
}

function startFeed(receive) {
  const known = new Map();
  let data = {}, tag = null;
  function publish() {
    const nodes = Array.from(known.values());
    if (!nodes.length) nodes.push(lost({id:"", name:"Feed", location:"No data"}));
    receive(nodes, data);
    if (jetsonMode) window.jetsonPanel?.update(nodes,data);
  }
  // Check expiry separately from request completion so a hung producer cannot freeze readings.
  function expire(force = false) {
    let changed = false;
    for (const [id, node] of known) {
      if (node.timestamp && (force || !freshStamp(node.timestamp))) {
        known.set(id, lost(node));
        changed = true;
      }
    }
    if (data.system?.timestamp && !freshStamp(data.system.timestamp)) {
      data.system = {};
      changed = true;
    }
    if (force) {
      changed ||= tag !== null;
      data = {};
    }
    // Recovery must fetch a whole frame even if the producer restored identical bytes.
    if (changed || force) tag = null;
    if (changed) publish();
  }
  async function poll() {
    try {
      const headers = tag ? {"If-None-Match":tag} : {};
      const response = await fetch(feed, {headers, cache:"no-store", signal:AbortSignal.timeout(3000)});
      if (response.status === 304 && tag) return expire();
      if (!response.ok) throw Error();
      const frame = await response.json();
      if (!Array.isArray(frame.nodes) || !frame.nodes.length ||
          frame.nodes.some(n => typeof n?.id !== "string" || !Array.isArray(n.alerts) || !n.readings || !n.predictions)) {
        throw Error("Invalid snapshot");
      }
      tag = response.headers.get("ETag");
      if (jetsonMode) {
        if (frame.source !== "jetson" || !Number.isInteger(frame.ttl_ms) ||
            frame.ttl_ms < 2000 || frame.ttl_ms > 60000) throw Error("Invalid Jetson frame");
        lifetimeMs = frame.ttl_ms;
      }
      data = frame;
      const present = new Set();
      for (const incoming of data.nodes) {
        const old = known.get(incoming.id);
        const current = freshStamp(incoming.timestamp) && incoming.timestamp >= (old?.lastStamp || 0);
        const next = current ? incoming : lost(old || incoming);
        next.lastStamp = current ? incoming.timestamp : old?.lastStamp;
        known.set(next.id, next);
        present.add(next.id);
      }
      for (const [id, node] of known) {
        if (node.timestamp && !present.has(id)) known.set(id, lost(node));
      }
      publish();
    } catch {
      expire(true);
    } finally {
      setTimeout(poll,1000);
    }
  }
  publish();
  poll();
  setInterval(expire,250);
  document.addEventListener("visibilitychange", () => expire());
}
