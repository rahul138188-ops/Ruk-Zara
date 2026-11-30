"use strict";
const $ = id => document.getElementById(id);
const modes = [...document.querySelectorAll("[data-mode]")];
const names = {whisper:"Whisper Large v3 Turbo",qwen:"Qwen2.5 · 3B Q4_K_M",emotion:"Emotion2Vec Plus Base"};
const colors = {LOW:"var(--mint)",MEDIUM:"var(--yellow)",HIGH:"var(--red)",UNCERTAIN:"var(--yellow)"};
let mode="mic", busy=false, entries=0, mic=null, saved=null, controller=null;
const notice = text => { $("notice").textContent=text; };
function element(tag,text) { const e=document.createElement(tag); e.textContent=text; return e; }
function setBusy(value) {
  busy=value;
  for (const e of [...modes,$("start"),$("clear"),$("threshold"),$("chunk"),$("speechLanguage"),$("consent")]) e.disabled=value;
}
function releaseRecording() {
  const player=$("playRecording");player.pause();player.removeAttribute("src");player.load();player.hidden=true;
  if(saved) URL.revokeObjectURL(saved);
  saved=null; $("save").hidden=true; $("save").removeAttribute("href");
}
function reset() {
  releaseRecording(); entries=0; $("turnCount").textContent="0 ENTRIES";
  $("timeline").replaceChildren(element("li","Transcribed speech and text appear here."));
  $("timeline").firstChild.className="empty";
  $("findings").replaceChildren(); $("details").replaceChildren(); $("alert").hidden=true;
  $("riskCard").style.removeProperty("--accent"); $("dial").style.setProperty("--value","0%");
  for(const [id,value] of Object.entries({level:"Standby",score:"0",latency:"—",lang:"—",riskTag:"AWAITING INPUT",
    verdict:"No assessment yet.",reason:"The assessment will appear after analysis."})) $(id).textContent=value;
}
function modelStatus(data) {
  const nodes=Object.entries(names).map(([k,name])=>{
    const info=data[k]||{}; const el=element("div","");
    el.append(element("b",name),element("strong",[info.state||"unavailable",info.device?.toUpperCase()].filter(Boolean).join(" · ")));
    if(info.note) el.append(element("span",info.note));
    return el;
  });
  $("models").replaceChildren(...nodes);
}
async function refresh() {
  try {
    const response=await fetch("/model-status"); if(!response.ok) throw Error();
    modelStatus(await response.json());
    const runtime=await fetch("/runtime");
    if(runtime.ok){const {process_cpu_percent:cpu,gpu}=await runtime.json();
      $("usage").textContent="App CPU "+cpu+"%"+(gpu?"  ·  "+gpu.name+" "+gpu.utilization+"%  ·  "+gpu.used_mib+" / "+gpu.total_mib+" MiB VRAM":"  ·  GPU telemetry unavailable");}
     $("service").textContent="Local service online"; $("onlineLamp").className="on";
  } catch { $("service").textContent="Service offline"; $("onlineLamp").className=""; }
}
function timeline(rows) {
  for(const row of rows) {
    if(!entries) $("timeline").replaceChildren();
    entries++;
    const li=element("li",""); const stamp=row.start==null?"Text":row.start.toFixed(1)+" – "+row.end.toFixed(1)+" s";
    const label=element("span",stamp); label.className="stamp"; li.append(label,document.createTextNode(row.text));
    $("timeline").append(li);
  }
  $("turnCount").textContent=entries+" "+(entries===1?"ENTRY":"ENTRIES");
  $("timeline").scrollTop=$("timeline").scrollHeight;
}
function speakScamWarning() {
  if (!("speechSynthesis" in window)) return;
  const warning = new SpeechSynthesisUtterance(
    "Be careful. This could be a scam. Pause and verify the request before sharing anything or sending money."
  );
  warning.lang = "en-IN";
  warning.rate = 0.95;
  window.speechSynthesis.speak(warning);
}

function render(r, addRows=true) {
  if(addRows) timeline(r.segments);
  $("score").textContent=r.risk_score; $("dial").style.setProperty("--value",r.risk_score+"%");
  $("riskCard").style.setProperty("--accent",colors[r.risk_level]); $("riskTag").textContent="ASSESSED";
  $("level").textContent={LOW:"Low risk",MEDIUM:"Suspicious",HIGH:"High risk",UNCERTAIN:"Uncertain"}[r.risk_level];
  $("verdict").textContent=r.scam_detected===true?"Potential scam detected":r.scam_detected===false?"No scam indicated in context":"Evidence is inconclusive";
  $("latency").textContent=(r.inference_time_ms/1000).toFixed(2)+" s"; $("lang").textContent=r.detected_language||"—";
  $("reason").textContent=r.reasoning_summary;
  $("findings").replaceChildren(...r.supporting_evidence.map(e=>{
    const q=element("blockquote",e.quote); q.append(element("small",(e.sign||"Context")+(e.start==null?"":" · "+e.start.toFixed(1)+" s"))); return q;
  }));
  const cue=r.emotional_cues;
  let tone="No acoustic reading for this interval.";
  if(cue?.label) tone=(cue.previous_label && cue.previous_label!==cue.label?cue.previous_label+" → ":"")+cue.label+" · voice model output";
  if(cue?.unavailable) tone=cue.unavailable;
  const details={"Conversation summary":r.conversation_summary,"Apparent request":r.apparent_intent,"Vocal expression":tone,"Suggested action":r.recommended_action};
  $("details").replaceChildren();
  for(const [k,v] of Object.entries(details)) if(v) $("details").append(element("dt",k),element("dd",v));
  if(r.context_trimmed) $("details").append(element("dd","The context window contains selected recent and cited speech."));
  if(r.alert) {
    $("alert").textContent="Warning threshold reached. "+r.recommended_action;
    $("alert").hidden=false;
    speakScamWarning();
  }
  else if(r.risk_level==="LOW" || (r.risk_level!=="UNCERTAIN" && r.risk_score<Number($("threshold").value))) $("alert").hidden=true;
  modelStatus(r.model_status);
}
function draw(analyser=null) {
  const canvas=$("scope"), ctx=canvas.getContext("2d"); canvas.width=canvas.offsetWidth*devicePixelRatio||600; canvas.height=74*devicePixelRatio;
  ctx.clearRect(0,0,canvas.width,canvas.height); ctx.strokeStyle="#84edc7"; ctx.lineWidth=1.7*devicePixelRatio; ctx.beginPath();
  const data=new Uint8Array(256);
  if(analyser) analyser.getByteTimeDomainData(data); else data.fill(128);
  data.forEach((y,i)=>{const x=i*canvas.width/255,h=y*canvas.height/256; if(!i)ctx.moveTo(x,h);else ctx.lineTo(x,h);}); ctx.stroke();
  if(analyser && mic?.analyser===analyser) requestAnimationFrame(()=>draw(analyser));
}
function wav(buffers) {
  const len=buffers.reduce((n,b)=>n+b.byteLength,0), header=new ArrayBuffer(44), v=new DataView(header);
  function str(pos,s){[...s].forEach((c,i)=>v.setUint8(pos+i,c.charCodeAt(0)));}
  str(0,"RIFF");v.setUint32(4,36+len,true);str(8,"WAVE");str(12,"fmt ");v.setUint32(16,16,true);
  v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);
  v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,"data");v.setUint32(40,len,true);
  return new Blob([header,...buffers],{type:"audio/wav"});
}
function showRecording(session) {
  if(saved || !session.recording.length)return;
  saved=URL.createObjectURL(wav(session.recording));
  $("save").href=saved;
  $("save").hidden=false;
  $("playRecording").src=saved;
  $("playRecording").hidden=false;
}
function endMic(session,message) {
  if(mic!==session)return;
  mic=null;
  session.stream?.getTracks().forEach(t=>t.stop());
  if(session.ctx && session.ctx.state!=="closed") session.ctx.close().catch(()=>{});
  if(session.ws && session.ws.readyState<2) session.ws.close();
  showRecording(session);
  $("scopeLabel").textContent="Microphone idle"; draw(); $("stop").hidden=true; setBusy(false); notice(message); refresh();
}
function pump(s) {
  if(mic!==s || !s.ready || s.inFlight || s.ws.readyState!==WebSocket.OPEN)return;
  if(s.queue.length) { s.inFlight=true; s.ws.send(s.queue.shift()); }
  else if(s.flushed && !s.stopSent){s.stopSent=true;s.ws.send(JSON.stringify({type:"stop"}));}
}
function stopMic(s,reason) {
  if(!s || s.stopping)return;
  s.stopping=true; $("stop").disabled=true;
  notice(reason||"Finishing captured audio…");
  s.worklet?.port.postMessage("flush");
}
async function liveStart() {
  const s={queue:[],recording:[],total:0}; mic=s;
  try {
    s.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
    s.ctx=new AudioContext({sampleRate:16000});
    if(s.ctx.sampleRate!==16000) throw Error("Browser could not open a 16 kHz audio context.");
    await s.ctx.audioWorklet.addModule("/assets/capture.js");
    const source=s.ctx.createMediaStreamSource(s.stream);
    s.analyser=s.ctx.createAnalyser();s.analyser.fftSize=512;
    s.worklet=new AudioWorkletNode(s.ctx,"rz-capture",{processorOptions:{seconds:Number($("chunk").value)}});
    const mute=s.ctx.createGain(); mute.gain.value=0;
    s.ws=new WebSocket("ws://"+location.host+"/ws/live");
    s.ws.onopen=()=>s.ws.send(JSON.stringify({type:"start",consent:true,language:$("speechLanguage").value,chunk_seconds:Number($("chunk").value),threshold:Number($("threshold").value)}));
    s.ws.onmessage=async event=>{
      if(mic!==s)return;
      try {
        const m=JSON.parse(event.data);
        if(m.type==="ready"){
          source.connect(s.analyser);source.connect(s.worklet);s.worklet.connect(mute);mute.connect(s.ctx.destination);
          await s.ctx.resume();s.ready=true;$("scopeLabel").textContent="Microphone active";draw(s.analyser);
          $("stop").disabled=false;$("stop").hidden=false;notice("Listening. The first assessment includes model loading.");
        } else if(m.type==="transcript"){timeline(m.segments);s.inFlight=false;pump(s);if(m.segments.length) {
            if($("riskTag").textContent==="AWAITING INPUT" || ($("riskTag").textContent==="ASSESSED" && $("score").textContent==="0")) {
              $("score").textContent="40";$("dial").style.setProperty("--value","40%");
              $("riskCard").style.setProperty("--accent",colors.UNCERTAIN);
              $("riskTag").textContent="PENDING";$("level").textContent="Assessing speech";
              $("verdict").textContent="Waiting for evidence.";
            }
            notice("Speech received. Assessing context…");
          } else notice("Listening for clear speech…");}
        else if(m.type==="assessment"){render(m.result,false);notice(s.stopping?"Finishing captured audio…":"Monitoring · "+s.queue.length+" queued chunks");}
        else if(m.type==="done") endMic(s,"Capture complete.");
        else if(m.type==="error") endMic(s,m.message);
      } catch(error){endMic(s,error.message);}
    };
    s.worklet.port.onmessage=e=>{
      if(mic!==s)return;
      if(e.data==="flushed") {
        s.flushed=true;s.stream.getTracks().forEach(t=>t.stop());s.analyser=null;draw();
        $("scopeLabel").textContent="Capture stopped";showRecording(s);pump(s);return;
      }
      s.recording.push(e.data);s.queue.push(e.data);s.total+=e.data.byteLength;
      if(s.total>=600*32000) stopMic(s,"Session reached the ten-minute limit. Finishing queued audio…");
      pump(s);
    };
    s.ws.onerror=()=>endMic(s,"Live connection failed. Check the local server.");
    s.ws.onclose=()=>endMic(s,"Live session disconnected.");
    s.stream.getAudioTracks()[0].onended=()=>stopMic(s,"Microphone disconnected. Finishing captured audio…");
  } catch(error){endMic(s,error.message);}
}
async function readEvents(response) {
  const reader=response.body.getReader(), decoder=new TextDecoder();let pending="",doneEvent=false;
  while(true){
    const {done,value}=await reader.read();
    pending+=decoder.decode(value||new Uint8Array(),{stream:!done});
    const lines=pending.split("\n");pending=lines.pop();
    for(const line of lines){if(!line.trim())continue;const event=JSON.parse(line);
      if(event.type==="error")throw Error(event.message);
      if(event.type==="assessment"){render(event.result);notice("Reviewed through "+event.offset.toFixed(1)+" s chunk.");}
      if(event.type==="done")doneEvent=true;
    }
    if(done)break;
  }
  if(!doneEvent)throw Error("The server disconnected before finishing this recording.");
}
$("start").onclick=async()=>{
  if(busy)return;
  if(!$("threshold").reportValidity()||!$("threshold").value)return;
  if(mode==="mic"&&!$("consent").checked){notice("Confirm everyone’s consent before monitoring.");return;}
  if(mode==="file"&&!$("upload").files[0]){notice("Choose an audio recording first.");return;}
  if(mode==="text"&&!$("words").value.trim()){notice("Enter a conversation first.");return;}
  reset();setBusy(true);notice("Starting analysis…");
  if(mode==="mic"){await liveStart();return;}
  try{
    controller=new AbortController();const query="?threshold="+$("threshold").value+"&chunk_seconds="+$("chunk").value+"&language="+$("speechLanguage").value;
    const text=mode==="text";const response=await fetch((text?"/predict/text":"/predict/progressive")+query,{
      method:"POST",signal:controller.signal,headers:{"Content-Type":text?"application/json":"application/octet-stream"},
      body:text?JSON.stringify({text:$("words").value}):$("upload").files[0]});
    if(!response.ok){const payload=await response.json();throw Error(typeof payload.detail==="string"?payload.detail:"Invalid input.");}
    if(text) render(await response.json());else await readEvents(response);notice("Analysis complete.");
  }catch(error){notice(error.message);} finally{controller=null;setBusy(false);refresh();}
};
$("stop").onclick=()=>stopMic(mic);
$("clear").onclick=()=>{reset();$("upload").value="";$("words").value="";$("consent").checked=false;notice("Session cleared.");};
for(const btn of modes) btn.onclick=()=>{
  if(busy)return;mode=btn.dataset.mode;
  for(const b of modes){const active=b===btn;b.setAttribute("aria-pressed",String(active));$(b.dataset.mode).hidden=!active;}
  $("chunkLabel").hidden=$("speechLanguageLabel").hidden=mode==="text";
  $("start").textContent={mic:"Start monitoring",text:"Analyse text",file:"Analyse recording"}[mode];draw();
};
window.addEventListener("pagehide",()=>{controller?.abort();if(mic)endMic(mic,"Session closed.");releaseRecording();});
refresh();setInterval(refresh,5000);draw();
fetch("/health").then(r=>r.json()).then(h=>{if(!busy){if(![...$("chunk").options].some(o=>Number(o.value)===h.chunk_seconds)) $("chunk").add(new Option(String(h.chunk_seconds))); $("chunk").value=h.chunk_seconds;$("speechLanguage").value=h.language;$("threshold").value=h.threshold;}}).catch(()=>{});

