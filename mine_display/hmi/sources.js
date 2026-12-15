"use strict";

const feed = document.documentElement.dataset.feed;
const demoScenes = ["Critical", "Warning", "Normal", "Signal loss", "Danger"];
let scene = 1;
const priority = ["critical", "danger", "fault", "warning", "review", "normal"];
const strongest = (a, b) => priority.indexOf(a.severity) - priority.indexOf(b.severity) ||
  Number(!!a.last) - Number(!!b.last);

function lost(node) {
  const reported = (node.alerts || []).filter(a => a.key !== "connection").map(a => ({...a, last: true}));
  return {
    id: node.id, name: node.name, tunnel: node.tunnel, location: node.location,
    lastStamp: node.lastStamp,
    timestamp: null, readings: {}, predictions: {},
    alerts: [...reported, {key:"connection", title:"Signal lost", severity:"fault"}].sort(strongest)
  };
}

// Three synthetic streams. There is no fallback from the local feed to this data.
function simulate(index, tick, now) {
  const name = "Node 0" + (index + 1);
  const node = { id:name, name, tunnel:"Tunnel 01", location:"Tunnel 01 · " + name, timestamp:now, alerts:[] };
  if (index === 1 && scene === 3) return lost(node);
  const critical = index === 1 && scene === 0;
  const warning = index === 1 && scene === 1;
  const wave = (base, spread, seed) => {
    const t = tick / (6 + seed * .7) + index * 23 + seed;
    return base + spread * (.54 * Math.sin(t * .45) + .28 * Math.cos(t * 1.15) + .2 * Math.sin(t * 2.7));
  };
  const methane = Math.round(wave(critical ? 13400 : warning ? 1420 : [352,435,292][index],
    critical ? 320 : warning ? 65 : 34, 5) + (critical || warning ? Math.min(0,tick) * (critical ? 12 : .95) : 0));
  node.readings = {
    MQ4_CH4_ppm: methane, MQ7_CO_ppm: wave(6 + index * 2, 1.6, 22),
    O2_pct: wave(20.9-index*.12, .09, 12), air_velocity_mps: wave(1.63+index*.32, .21, 27),
    MQ136_H2S_ppm: wave(1.1 + index * .3, .3, 7), MG811_CO2_ppm: Math.round(wave(463, 27, 5)),
    H2_ppm: wave(5, 1, 6), MQ135_NH3_ppm: wave(4, .4, 22), MQ2_LPG_ppm: wave(35, 4, 3),
    CNG_ppm: wave(8, 2, 2), MQ135_NOx_ppm: wave(1.8, .4, 0), MQ3_Benzene_ppm: wave(.21, .06, 18),
    MQ2_Smoke_ppm: wave(12, 2, 1), MQ3_Alcohol_ppm: wave(.5, .1, 10),
    MQ2_CH4_ppm: wave(340, 40, 9), MQ2_CO_ppm: wave(7, 1, 22), MQ135_CO2_ppm: wave(467, 23, 9),
    temp: wave(23.2 + index * 1.4, .65, 31), humidity: wave(56 + index * 4, 3, 7),
    PM25_Dust_ugm3: wave(18 + index * 4, 3, 13), humidex: wave(27, 1, 9), air_quality_score: .81,
    vibration_pulses: Math.round(wave(3 + index, 2, 35)), predicted_ppv: wave(.6, .2, 18),
    ultrasonic_distance: wave(3, .02, 21), min_distance: wave(2.4, .32, 5), velocity: 0,
    acceleration: 0, steering_decision:"Forward", max_charge: 21, num_holes: 12, distance: 506
  };
  node.predictions = Object.fromEntries(Object.keys(catalog.Models).map(key => [key, 0]));
  Object.assign(node.predictions, {
    ch4_severity: critical ? 2 : Number(warning),
    multigas_Methane: Number(critical || warning),
    methane_hazard: Number(critical || warning),
    mq4_class: 2, device_state: critical ? "EMERGENCY" : "IDLE", coherence_residual: .024
  });
  if (critical) node.alerts.push({key:"MQ4_CH4_ppm", severity:"critical", title:"Methane"});
  if (warning) node.alerts.push({key:"MQ4_CH4_ppm", severity:"warning", title:"Methane"});
  if (scene === 0 && index === 2) {
    node.readings.MQ7_CO_ppm += 22;
    node.predictions.co_severity = 1;
    node.alerts.push({key:"MQ7_CO_ppm", severity:"warning", title:"Carbon monoxide"});
  }
  if (scene === 4 && index === 0) {
    node.readings.min_distance = .43;
    node.alerts.push({key:"min_distance",severity:"danger",title:"Low clearance"});
  }
  return node;
}

function demoSnapshot(tick, now) {
  return [0,1,2].map(i => simulate(i,tick,now));
}

function startFeed(receive) {
  const known = new Map();
  let data = {};
  function publish() {
    const nodes = Array.from(known.values());
    if (!nodes.length) nodes.push(lost({id:"", name:"Feed", location:"No data"}));
    receive(nodes, data);
  }
  // Check expiry separately from request completion so a hung producer cannot freeze readings.
  function expire(force = false) {
    let changed = false;
    for (const [id, node] of known) {
      if (node.timestamp && (force || Date.now() - node.timestamp >= 6000)) {
        known.set(id, lost(node));
        changed = true;
      }
    }
    if (force) data = {};
    if (changed || force) publish();
  }
  async function poll() {
    try {
      const response = await fetch(feed, {cache:"no-store", signal:AbortSignal.timeout(3000)});
      if (!response.ok) throw Error();
      data = await response.json();
      const present = new Set();
      for (const incoming of data.nodes) {
        const old = known.get(incoming.id);
        const age = Date.now() - incoming.timestamp;
        const fresh = incoming.timestamp && age >= 0 && age < 6000 &&
          incoming.timestamp >= (old?.lastStamp || 0);
        const next = fresh ? incoming : lost(old || incoming);
        next.lastStamp = fresh ? incoming.timestamp : old?.lastStamp;
        known.set(next.id, next);
        present.add(next.id);
      }
      for (const [id, node] of known) {
        if (!present.has(id)) known.set(id, lost(node));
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
