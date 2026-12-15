const shapes = {
  oxygen: '<circle cx="9" cy="12" r="6"/><path d="M13 7a6 6 0 1 1 0 10"/>',
  wind: '<path d="M3 7h10a2.5 2.5 0 1 0-2.5-2.5M2 12h17a2.5 2.5 0 1 0-2.5-2.5M5 17h8a2.5 2.5 0 1 1-2.5 2.5"/>',
  nodes: '<rect x="9" y="2" width="6" height="6" rx="1"/><path d="M12 8v4m-7 4v-4h14v4"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/>',
  molecule: '<circle cx="12" cy="5" r="3"/><circle cx="5" cy="17" r="3"/><circle cx="19" cy="17" r="3"/><path d="M10 8 6 14m8-6 4 6M8 17h8"/>',
  normal: '<circle cx="12" cy="12" r="9.5"/><path stroke-width="2.6" d="m7.5 12 3 3 6-6"/>',
  critical: '<path d="m8 2-6 6v8l6 6h8l6-6V8l-6-6Z"/><path stroke-width="3" d="M12 7v5m0 4.5v.1"/>',
  fault: '<path d="M2 8q10-9 20 0M5 12q7-6 14 0m-11 4q4-3 8 0m-4 4h.01M3 2l18 20"/>',
  mine: '<path d="M2 21v-9a10 10 0 0 1 20 0v9H2Zm5 0v-9a5 5 0 0 1 10 0v9M2 13h5m10 0h5M9 5l1 2m5-2-1 2"/>',
  model: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 9h6v6H9z"/>',
  sound: '<path d="M3 9h4l5-5v16l-5-5H3ZM16 8q4 4 0 8m3-11q6 7 0 14"/>',
  left: '<path d="m15 5-7 7 7 7"/>',
  list: '<path d="M8 5h13M8 12h13M8 19h13M3 5h.1M3 12h.1M3 19h.1"/>',
  pin: '<path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.7"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  next: '<path d="m9 5 7 7-7 7"/>',
  back: '<path d="m10 5-7 7 7 7M3 12h18"/>',
  open: '<path d="M6 18 18 6M7 6h11v11"/>',
  expand: '<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/>',
  shrink: '<path d="M8 4v5H3m18 0h-5V4m0 16v-5h5m-18 0h5v5"/>',
  warning: '<path fill="currentColor" stroke="none" fill-rule="evenodd" d="M10.1 3.4a2.2 2.2 0 0 1 3.8 0l9 15.4a2.2 2.2 0 0 1-1.9 3.3H3a2.2 2.2 0 0 1-1.9-3.3ZM11 9v5a1 1 0 0 0 2 0V9a1 1 0 0 0-2 0Zm-.3 9a1.3 1.3 0 1 0 2.6 0 1.3 1.3 0 1 0-2.6 0"/>',
  flame: '<path d="M12 22c-7 0-10-7-6-13 0 2 1 3 2 3 2-3 4-6 3-10 4 2 9 8 9 13 0 4-4 7-8 7Z"/><path d="M10 21c-3-3 1-5 2-8 1 3 5 5 2 8"/>',
  cloud: '<path d="M6 18a5 5 0 0 1-.5-10 7 7 0 0 1 13.3 2A4.1 4.1 0 0 1 18 18Z"/><path d="M5 8q3 0 4 2"/>',
  dust: '<circle cx="6" cy="6" r="2"/><circle cx="16" cy="4" r="1"/><circle cx="12" cy="12" r="2.5"/><circle cx="19" cy="18" r="2.3"/><circle cx="6" cy="19" r="1.4"/><path stroke-width="2.8" d="M21 10h0M3 13h0m9 8h0"/>',
  thermometer: '<path d="M9 14V5a3 3 0 1 1 6 0v9a5 5 0 1 1-6 0Zm3-5v8M18 5h2m-2 4h1"/><circle cx="12" cy="17.5" r="1" fill="currentColor"/>',
  drop: '<path d="M12 2C10 6 4.5 11 4.5 15a7.5 7.5 0 0 0 15 0C19.5 11 14 6 12 2Z"/><path d="M8 15q0 3 3 3.5"/>',
  pulse: '<path d="M1 12h4l3-9 5 18 4-14 2 5h4"/>',
  distance: '<path d="M2 5v14M22 5v14M6 12h12M9 8l-4 4 4 4m6-8 4 4-4 4"/>',
  monitor: '<g rx="1.4"><rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/></g>',
  alerts: '<path d="M18.5 10a6.5 6.5 0 1 0-13 0c0 5-3 5-3 7q0 1 2 1h15q2 0 2-1c0-2-3-2-3-7M10 21a3 3 0 0 0 4 0M12 2v1"/>',
  safety: '<path d="M12 2 3.5 5.5v6q0 7 8.5 10.5 8.5-3.5 8.5-10.5v-6Z"/><path d="m8.5 12 2.4 2.4 4.8-5"/>',
  settings: '<path d="M3 6h4m5 0h9M3 12h10m5 0h3M3 18h2m5 0h11"/><circle cx="9.5" cy="6" r="2.3"/><circle cx="15.5" cy="12" r="2.3"/><circle cx="7.5" cy="18" r="2.3"/>',
  box: '<rect x="3" y="3" width="18" height="18" rx="4"/>',
  checked: '<rect x="3" y="3" width="18" height="18" rx="4"/><path d="m7 12 3.5 3.5L17 9"/>'
};

function icon(name, extra = "") {
  return `<svg class="icon ${extra}" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${shapes[name]}</svg>`;
}
