// Demo UI: one WebSocket per call. Binary frames are audio; JSON frames are UI updates.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const inr = (n) => "₹" + Number(n || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });

let retailers = [], ws = null, inCall = false;
let mic = null;                                  // {ctx, node, stream}
let play = { ctx: null, next: 0, sources: [] };  // agent audio playback
let lastBubble = null;
const lat = { lastVoice: 0, waiting: false };     // speech-to-reply latency, measured client-side

// ---------------------------------------------------------------- tabs
document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "list") loadCallList();
  if (b.dataset.tab === "oms") loadOms();
});

// ---------------------------------------------------------------- retailers
async function loadRetailers() {
  retailers = await (await fetch("/api/retailers")).json();
  const due = new Set((await (await fetch("/api/call-list")).json()).calls.map((c) => c.Retailer_ID));
  $("retailer").innerHTML = retailers.map((r) => {
    const flag = r.Do_Not_Call_Flag === "Yes" ? " ⛔ DNC" : due.has(r.Retailer_ID) ? " • due" : "";
    return `<option value="${r.Retailer_ID}">${r.Retailer_ID} · ${esc(r.Retailer_Name)} · ${esc(r.City)} · ${r.Preferred_Language}${flag}</option>`;
  }).join("");
  if (!$("retailer").dataset.init) { $("retailer").value = "R002"; $("retailer").dataset.init = 1; }
  showRetailer();
}
function showRetailer() {
  const r = retailers.find((x) => x.Retailer_ID === $("retailer").value);
  if (!r) return;
  $("rcard").innerHTML = [["Shop", r.Retailer_Name], ["City", r.City], ["Language", r.Preferred_Language],
    ["Distributor", r.Distributor_ID], ["Calling window", r.Preferred_Calling_Window],
    ["Do not call", r.Do_Not_Call_Flag]].map(([k, v]) => `<div><span>${k}</span><span>${esc(v)}</span></div>`).join("");
  if (!inCall) $("sttLang").value = LANG_CODE[r.Preferred_Language] || "hi-IN";
}
$("retailer").onchange = showRetailer;

// ---------------------------------------------------------------- transcript
function bubble(role, text, append) {
  const t = $("transcript");
  if (append && lastBubble && lastBubble.dataset.role === role && !lastBubble.dataset.final) {
    lastBubble.querySelector(".txt").textContent += text;
  } else {
    const d = document.createElement("div");
    d.className = "msg " + role;
    d.dataset.role = role;
    const who = role === "agent" ? "Priya (agent)" : role === "retailer" ? "Retailer" : "";
    d.innerHTML = (who ? `<span class="who">${who}</span>` : "") + `<span class="txt"></span>`;
    d.querySelector(".txt").textContent = text;
    t.appendChild(d);
    lastBubble = d;
  }
  if (!append) lastBubble.dataset.final = 1;
  t.scrollTop = t.scrollHeight;
}
function toolLine(m) {
  const t = $("transcript"), d = document.createElement("div");
  const args = Object.entries(m.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  d.className = "msg tool" + (m.ok ? "" : " err");
  d.textContent = `⚙ ${m.name}(${args}) → ${m.ok ? "ok" : m.error || "failed"}`;
  t.appendChild(d);
  lastBubble = d;
  t.scrollTop = t.scrollHeight;
}

// ---------------------------------------------------------------- side panels
const STAGES = ["GREET", "VERIFY", "REPLENISH", "CROSS_SELL", "READ_BACK", "CONFIRMED"];
const STAGE_LABEL = { GREET: "Greet", VERIFY: "Verify", REPLENISH: "Reorder", CROSS_SELL: "Cross-sell",
  READ_BACK: "Read-back", CONFIRMED: "Confirmed", CALLBACK: "Callback", ESCALATED: "Escalated",
  NO_ORDER: "No order", CANCELLED: "Cancelled", DNC: "Do not call", WRONG_PERSON: "Wrong person" };
function renderStage(stage) {
  const exit = !STAGES.includes(stage), at = exit ? -1 : STAGES.indexOf(stage);
  $("stages").innerHTML = STAGES.map((s, i) =>
    `<span class="stage ${i < at ? "done" : i === at ? "now" : ""}">${STAGE_LABEL[s]}</span>`).join("") +
    (exit ? `<span class="stage exit">${STAGE_LABEL[stage] || stage}</span>` : "");
}
function renderCart(c) {
  if (!c.lines || !c.lines.length) { $("cart").className = "empty"; $("cart").textContent = "Empty"; return; }
  $("cart").className = "";
  $("cart").innerHTML = `<table><thead><tr><th>Product</th><th class="num">Qty</th><th class="num">Price</th><th class="num">Value</th></tr></thead><tbody>` +
    c.lines.map((l) => `<tr><td>${esc(l.product)} <span class="tag">${esc(l.pack_size)}</span></td><td class="num">${l.quantity_units}</td><td class="num">${inr(l.unit_price_inr)}</td><td class="num">${inr(l.line_value_inr)}</td></tr>`).join("") +
    `</tbody><tfoot><tr><td colspan="3">Total (distributor billing price)</td><td class="num">${inr(c.total_value_inr)}</td></tr></tfoot></table>`;
}
const EV_TAG = { complaint: "bad", escalation: "bad", wrong_person: "bad", do_not_call: "bad", oms_push_failed: "bad",
  callback: "warn", discount_request: "warn", order_confirmed: "good", oms_push: "good", cross_sell: "", market_insight: "warn" };
const EV_HIDE = new Set(["cart_set", "cart_remove", "tool", "turn", "stage", "filler"]);
function renderEvents(events) {
  const shown = (events || []).filter((e) => !EV_HIDE.has(e.type));
  if (!shown.length) { $("events").className = "empty"; $("events").textContent = "None"; return; }
  $("events").className = "";
  $("events").innerHTML = shown.map((e) => {
    const { type, ...rest } = e;
    const detail = Object.entries(rest).filter(([, v]) => v !== "" && v !== null).map(([k, v]) => `${k}: ${esc(typeof v === "object" ? JSON.stringify(v) : v)}`).join(" · ");
    return `<div class="ev"><span class="tag ${EV_TAG[type] ?? ""}">${type}</span>${detail}</div>`;
  }).join("");
}
function renderOrder(order, oms) {
  $("order").className = "";
  $("order").innerHTML = (oms ? `<div class="banner show ${oms.ok ? "good" : "bad"}" style="margin:0 0 8px">${oms.ok
    ? "Accepted by distributor OMS · " + esc(oms.response.oms_reference)
    : "OMS push failed (order saved locally): " + esc(oms.response.error || "")}</div>` : "") +
    `<pre>${esc(JSON.stringify(order, null, 2))}</pre>`;
}
function showLatency(ms, what) { $("latency").textContent = `Response latency: ${(ms / 1000).toFixed(2)} s (${what})`; }
function banner(kind, text) { $("banner").className = "banner show " + kind; $("banner").textContent = text; }
function status(text, live) { $("status").textContent = text; $("dot").className = "dot" + (live ? " live" : ""); }

// ---------------------------------------------------------------- audio out (24 kHz PCM16)
function playPcm(buf) {
  if (!play.ctx) return;
  const pcm = new Int16Array(buf), f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  const ab = play.ctx.createBuffer(1, f.length, 24000);
  ab.copyToChannel(f, 0);
  const src = play.ctx.createBufferSource();
  src.buffer = ab;
  src.connect(play.ctx.destination);
  const at = Math.max(play.next, play.ctx.currentTime + 0.04);
  src.start(at);
  play.next = at + ab.duration;
  play.sources.push(src);
  src.onended = () => { play.sources = play.sources.filter((s) => s !== src); };
}
function stopPlayback() { play.sources.forEach((s) => { try { s.stop(); } catch {} }); play.sources = []; play.next = 0; }
const agentSpeaking = () => (play.ctx && play.ctx.currentTime < play.next) || speechSynthesis.speaking;
const headphones = () => $("headphones").checked;

// ---------------------------------------------------------------- audio in (16 kHz PCM16)
async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/static/mic-worklet.js");
  const node = new AudioWorkletNode(ctx, "mic-processor");
  node.port.onmessage = (e) => {
    if (!ws || ws.readyState !== 1) return;
    if (!headphones() && agentSpeaking()) return;              // speakers: don't stream the agent's own voice
    // speech latency = end of the retailer's speech -> first agent audio (mic streams constantly)
    const pcm = new Int16Array(e.data);
    let sum = 0;
    for (let i = 0; i < pcm.length; i += 4) sum += (pcm[i] / 32768) ** 2;
    if (Math.sqrt(sum / (pcm.length / 4)) > 0.02 && !agentSpeaking()) { lat.lastVoice = performance.now(); lat.waiting = true; }
    ws.send(e.data);
  };
  ctx.createMediaStreamSource(stream).connect(node);
  mic = { ctx, node, stream };
}
function stopMic() {
  if (!mic) return;
  mic.stream.getTracks().forEach((t) => t.stop());
  mic.ctx.close();
  mic = null;
}

// ---------------------------------------------------------------- hybrid: browser speech-to-text
const LANG_CODE = { Hindi: "hi-IN", English: "en-IN", Marathi: "mr-IN", Tamil: "ta-IN", Telugu: "te-IN", Gujarati: "gu-IN",
  Kannada: "kn-IN", Malayalam: "ml-IN", Bengali: "bn-IN", Odia: "or-IN", Assamese: "as-IN" };
const UTTERANCE_GAP_MS = 700;      // silence after a final result before the utterance is sent
// Chrome sometimes never finalises the last words: they stayed grey ("listening…") and were lost when the
// recogniser restarted or the retailer spoke again (user, Dec 8). Unchanged interim text is sent after this.
const INTERIM_STALL_MS = 1500;
// §7.2: listening noises. With headphones they must not cut Priya off, and said while she talks (e.g. "haan
// haan" during the read-back) they are not an answer, so they are not sent at all.
const BACKCHANNEL = new Set(["hmm", "hm", "mm", "mmm", "achha", "accha", "acha", "haan", "han", "ha", "ji", "ok",
  "okay", "हां", "हाँ", "हा", "हो", "जी", "अच्छा", "हम्म", "हम", "ओके", "हूं", "बरं", "हं", "uh", "aha"]);
const isBackchannel = (text) => {
  const w = text.toLowerCase().split(/[\s,.!?।]+/).filter(Boolean);
  return w.length > 0 && w.length <= 2 && w.every((x) => BACKCHANNEL.has(x));
};
const ECHO_TAIL_MS = 400;          // room echo / late recogniser results after the agent stops
const stt = { rec: null, on: false, running: false, paused: false, quietSince: 0, guard: null,
  finals: "", timer: null, interimEl: null,
  interim: "", interimIdx: [], results: null, flushed: {}, duringAgent: false };   // flushed: result index -> text already sent

function interimBubble(text) {
  const t = $("transcript");
  if (!stt.interimEl) {
    stt.interimEl = document.createElement("div");
    stt.interimEl.className = "msg retailer interim";
    stt.interimEl.innerHTML = '<span class="who">Retailer (listening…)</span><span class="txt"></span>';
    t.appendChild(stt.interimEl);
  }
  stt.interimEl.querySelector(".txt").textContent = text;
  t.scrollTop = t.scrollHeight;
}
function clearInterim() { if (stt.interimEl) stt.interimEl.remove(); stt.interimEl = null; }

function flushInterim() {              // Chrome stalled before finalising: send what it heard so far
  if (!stt.interim) return sendUtterance();
  for (const i of stt.interimIdx) if (stt.results && stt.results[i]) stt.flushed[i] = stt.results[i][0].transcript;
  stt.finals += " " + stt.interim;
  stt.interim = ""; stt.interimIdx = [];
  sendUtterance();
}

function sendUtterance() {
  clearTimeout(stt.timer);
  const text = stt.finals.trim();
  const duringAgent = stt.duringAgent;
  stt.finals = ""; stt.duringAgent = false;
  clearInterim();
  if (!text || !ws || ws.readyState !== 1) return;
  if (duringAgent && isBackchannel(text)) return;     // "haan haan" while Priya talks: listening, not answering
  ws.send(JSON.stringify({ type: "text", text }));
  lat.lastVoice = performance.now(); lat.waiting = true;
}

function startStt() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { banner("bad", "This browser has no speech recognition. Use Chrome, or the Text mode."); return false; }
  const rec = new SR();
  rec.lang = $("sttLang").value;
  rec.continuous = true;
  rec.interimResults = true;
  rec.onresult = (e) => {
    if (stt.paused) return;
    let interim = "";
    const idx = [];
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      let txt = r[0].transcript;
      if (stt.flushed[i] !== undefined) {       // already sent while it was stuck: only new words count
        const sent = stt.flushed[i];
        txt = txt.startsWith(sent) ? txt.slice(sent.length) : "";
        if (r.isFinal) stt.flushed[i] = r[0].transcript;
        if (!txt.trim()) continue;
      }
      if (r.isFinal) stt.finals += " " + txt;
      else { interim += txt; idx.push(i); }
    }
    stt.interim = interim.trim(); stt.interimIdx = idx; stt.results = e.results;
    const heard = (stt.finals + " " + interim).trim();
    if (heard && agentSpeaking()) stt.duringAgent = true;
    if (heard && agentSpeaking() && headphones() && !isBackchannel(heard)) {   // barge-in: real words only
      stopPlayback();
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "barge_in" }));
    }
    if (heard) interimBubble(heard);
    clearTimeout(stt.timer);
    if (stt.finals.trim() && !interim.trim()) stt.timer = setTimeout(sendUtterance, UTTERANCE_GAP_MS);
    else if (interim.trim()) stt.timer = setTimeout(flushInterim, INTERIM_STALL_MS);
  };
  rec.onerror = (e) => {
    if (e.error === "no-speech" || e.error === "aborted") return;
    if (e.error === "language-not-supported") { banner("warn", `${rec.lang} not supported here; switched to Hindi.`); $("sttLang").value = "hi-IN"; }
    else if (e.error === "not-allowed") { banner("bad", "Microphone permission denied."); stt.on = false; }
    else banner("warn", "Speech recognition: " + e.error);
  };
  rec.onend = () => {                   // Chrome also stops by itself now and then
    stt.running = false;
    if (!stt.paused && (stt.finals.trim() || stt.interim)) flushInterim();   // don't lose unfinalised words
    stt.flushed = {}; stt.results = null; stt.interim = ""; stt.interimIdx = [];   // new session, new indexes
    resumeStt();
  };
  rec.onstart = () => { stt.running = true; };
  stt.rec = rec; stt.on = true; stt.paused = false;
  rec.start();
  // Turn-taking without headphones: recognition is OFF while the agent speaks (abort also discards the
  // echo it already heard) and comes back ECHO_TAIL_MS after the agent stops.
  stt.guard = setInterval(() => {
    if (!stt.on || headphones()) { if (stt.paused) { stt.paused = false; resumeStt(); } return; }
    if (agentSpeaking()) {
      stt.quietSince = 0;
      if (!stt.paused) {
        stt.paused = true;
        clearTimeout(stt.timer); stt.finals = ""; stt.interim = ""; stt.interimIdx = []; clearInterim();
        try { stt.rec.abort(); } catch {}
        $("status").textContent = "Priya is speaking… (mic paused)";
      }
    } else if (stt.paused) {
      stt.quietSince = stt.quietSince || performance.now();
      if (performance.now() - stt.quietSince > ECHO_TAIL_MS) {
        stt.paused = false;
        resumeStt();
        $("status").textContent = "Listening…";
      }
    }
  }, 100);
  return true;
}
function resumeStt() {
  if (!stt.on || stt.paused || stt.running || !stt.rec) return;
  try { stt.rec.lang = $("sttLang").value; stt.rec.start(); } catch {}
}
function stopStt() {
  stt.on = false;
  clearInterval(stt.guard);
  clearTimeout(stt.timer); stt.finals = ""; clearInterim();
  if (stt.rec) { try { stt.rec.abort(); } catch {} stt.rec = null; }
}
$("sttLang").onchange = () => { if (stt.rec) { try { stt.rec.stop(); } catch {} } };   // onend restarts with the new language

function speakFallback(text) {         // Gemini voice failed: browser voice so the call carries on
  const u = new SpeechSynthesisUtterance(text);
  u.lang = $("sttLang").value;
  speechSynthesis.speak(u);
}

// ---------------------------------------------------------------- call lifecycle
async function startCall() {
  const rid = $("retailer").value, mode = document.querySelector("input[name=mode]:checked").value;
  $("transcript").innerHTML = ""; lastBubble = null;
  renderCart({}); renderEvents([]); $("stages").innerHTML = ""; $("order").className = "empty"; $("order").textContent = "No order yet";
  $("banner").className = "banner"; $("latency").textContent = "";
  setInCall(true);
  status("Dialling…", true);
  if (mode === "voice") {
    try {
      play.ctx = new AudioContext({ sampleRate: 24000 });
      await startMic();
    } catch (e) {
      banner("bad", "Microphone unavailable: " + e.message + ". Use Text mode.");
      setInCall(false); status("Idle"); return;
    }
  }
  if (mode === "hybrid") {
    play.ctx = new AudioContext({ sampleRate: 24000 });
    if (!startStt()) { setInCall(false); status("Idle"); return; }
  }
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/call?retailer_id=${rid}&mode=${mode}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    if (typeof e.data === "string") return onMessage(JSON.parse(e.data));
    if (lat.waiting && lat.lastVoice) {
      showLatency(performance.now() - lat.lastVoice, "speech end → agent audio");
      lat.waiting = false;
    }
    playPcm(e.data);
  };
  ws.onclose = () => endLocal();
}
function onMessage(m) {
  switch (m.type) {
    case "blocked":
      banner("bad", `Call blocked: ${m.error}. ${m.agent_instruction || ""}`);
      bubble("system", "Do-not-call retailer: the agent refuses to dial.");
      break;
    case "call_started":
      status(`On call with ${m.retailer_name} (${m.mode}) · ${m.call_id}`, true);
      bubble("system", `Call ${m.call_id} connected · ${m.preferred_language} · ${m.mode} mode`);
      break;
    case "status": bubble("system", m.text); break;
    case "transcript": bubble(m.role, m.text, !m.final); break;
    case "turn_complete": if (lastBubble) lastBubble.dataset.final = 1; break;
    case "interrupted": stopPlayback(); if (lastBubble) lastBubble.dataset.final = 1; break;
    case "latency": lat.waiting = false; showLatency(m.ms, "typed turn → agent audio"); break;
    case "agent_state":
      if (inCall) status({ thinking: "Priya is thinking…", speaking: headphones() ? "Priya is speaking…" : "Priya is speaking… (mic paused)", listening: "Listening…" }[m.state] || m.state, true);
      break;
    case "timing":
      $("latency").textContent += m.llm_ms != null ? ` · agent ${(m.llm_ms / 1000).toFixed(1)} s (${m.llm_requests} req` +
        (m.quota_wait_ms > 300 ? `, ${(m.quota_wait_ms / 1000).toFixed(1)} s free-tier wait)` : ")") : "";
      $("latency").textContent += m.tts_first_audio_ms != null ? ` · voice ${(m.tts_first_audio_ms / 1000).toFixed(1)} s` : "";
      break;
    case "spoken_differs": bubble("system", "⚠ Voice actually said: " + m.text); break;
    case "tts_failed": lat.waiting = false; speakFallback(m.text); bubble("system", "Gemini voice slow/unavailable: browser voice used"); break;
    case "tts_restart": stopPlayback(); break;          // voice looped: drop it, the line is read again
    case "filler":                      // holding line while the agent thinks: greyed, not a reply
      bubble("filler", "Priya: " + m.text);
      if (!m.audio) speakFallback(m.text);
      break;
    case "tool": toolLine(m); break;
    case "cart": renderCart(m); break;
    case "stage": renderStage(m.stage); break;
    case "events": renderEvents(m.events); break;
    case "order": window._order = m.order; renderOrder(m.order); break;
    case "oms": renderOrder(window._order, m); break;
    case "error": banner("bad", "Error: " + m.text); break;
    case "call_ended": {
      renderEvents(m.events);
      const kind = m.outcome === "order_placed" ? "good" : ["escalated", "wrong_person", "do_not_call"].includes(m.outcome) ? "bad" : "warn";
      banner(kind, `Call ended · outcome: ${m.outcome}${m.order_id ? " · order " + m.order_id : ""}`);
      bubble("system", `Call ended (${m.reason})`);
      break;
    }
  }
}
function hangUp() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "hangup" }));
  stopPlayback();
}
function endLocal() {
  stopStt();
  // let the agent's goodbye finish playing before releasing audio
  const wait = play.ctx ? Math.max(0, (play.next - play.ctx.currentTime) * 1000) : 0;
  setTimeout(() => {
    stopMic();
    if (play.ctx) { play.ctx.close(); play.ctx = null; play.next = 0; }
  }, wait + 200);
  ws = null;
  setInCall(false);
  status("Idle");
  loadRetailers();
}
function setInCall(on) {
  inCall = on;
  $("startBtn").disabled = on; $("hangBtn").disabled = !on; $("retailer").disabled = on;
  $("chatText").disabled = !on; $("sendBtn").disabled = !on;
  if (on) $("chatText").focus();
}
$("startBtn").onclick = startCall;
$("hangBtn").onclick = hangUp;
$("chatForm").onsubmit = (e) => {
  e.preventDefault();
  const text = $("chatText").value.trim();
  if (!text || !ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({ type: "text", text }));
  lat.lastVoice = performance.now(); lat.waiting = true;
  $("chatText").value = "";
};

// ---------------------------------------------------------------- other tabs
async function loadCallList() {
  const d = await (await fetch("/api/call-list")).json();
  const dnc = d.skipped.filter((s) => s.reason === "do_not_call").length;
  $("callList").className = "";
  $("callList").innerHTML = `<p class="empty">${d.calls.length} retailers due today · ${d.skipped.length} skipped (${dnc} do-not-call, ${d.skipped.length - dnc} not due yet)</p>
    <table><thead><tr><th>Window</th><th>Retailer</th><th>City</th><th>Language</th><th>Segment</th><th class="num">Due ratio</th><th class="num">Typical order</th><th class="num">Priority</th></tr></thead><tbody>` +
    d.calls.map((c) => `<tr><td>${c.Preferred_Calling_Window}</td><td>${c.Retailer_ID} · ${esc(c.Retailer_Name)}</td><td>${esc(c.City)}</td><td>${c.Preferred_Language}</td><td>${c.Retailer_Segment}</td><td class="num">${c.due_ratio}</td><td class="num">${inr(c.Typical_Order_Value_INR)}</td><td class="num">${c.priority.toLocaleString("en-IN")}</td></tr>`).join("") +
    "</tbody></table>";
}
async function loadOms() {
  const d = await (await fetch("/oms/orders")).json();
  if (!d.length) { $("omsList").className = "empty"; $("omsList").textContent = "No orders received yet."; return; }
  $("omsList").className = "";
  $("omsList").innerHTML = `<table><thead><tr><th>OMS ref</th><th>Order</th><th>Received</th><th>Retailer</th><th>Distributor</th><th>Lines</th><th class="num">Value</th></tr></thead><tbody>` +
    d.map((o) => `<tr><td>${o.oms_reference}</td><td>${o.order_id}</td><td>${o.received_at}</td><td>${o.retailer_id} · ${esc(o.retailer_name)}</td><td>${o.distributor_id}</td><td>${o.lines.map((l) => `${esc(l.product)} ${esc(l.pack_size)} × ${l.quantity_units}`).join("<br>")}</td><td class="num">${inr(o.total_value_inr)}</td></tr>`).join("") +
    "</tbody></table>";
}
$("resetBtn").onclick = async () => {
  if (inCall) return;
  if (!confirm("Rebuild the database from the Excel? Demo orders, events and do-not-call changes are cleared.")) return;
  await fetch("/api/reset", { method: "POST" });
  await loadRetailers();
  banner("good", "Demo data reset.");
};

loadRetailers();
