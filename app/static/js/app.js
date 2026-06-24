let selectedVideoFile = null;
let webcamStream = null;
let webcamTimer = null;
let logTimer = null;
let webcamBusy = false;

const $ = (id) => document.getElementById(id);

function setStatus(text, ready=false) {
  $('statusText').textContent = text;
  document.querySelector('.status-pill').classList.toggle('ready', ready);
}

function updateClock() {
  const now = new Date();
  $('clock').textContent = now.toLocaleTimeString('en-GB', {hour12:false});
}
setInterval(updateClock, 1000);
updateClock();

function showCamImage(src) {
  const img = $('cam1Image');
  const ph = $('cam1Placeholder');
  img.src = src;
  img.style.display = 'block';
  ph.style.display = 'none';
}

function updateStats(stats={}) {
  $('peopleCount').textContent = stats.people ?? 0;
  $('compliantCount').textContent = stats.compliant ?? 0;
  $('activeViolations').textContent = stats.active_violations ?? 0;
  $('phoneViolations').textContent = stats.phone_violations ?? 0;
  const v = stats.active_violations ?? 0;
  $('cam1ViolationText').textContent = v > 0 ? `${v} confirmed active violation(s)` : 'No confirmed violations';
  drawDonut(stats.violation_types || {});
  drawBars(stats.violation_types || {});
}

function updateLogs(logs=[]) {
  $('logCount').textContent = `${logs.length} entries`;
  const body = $('logBody');
  body.innerHTML = '';
  if (!logs.length) {
    body.innerHTML = '<tr><td colspan="5">No confirmed violations yet.</td></tr>';
    return;
  }
  logs.slice(0, 60).forEach(row => {
    const tr = document.createElement('tr');
    const evidence = row.evidence ? `<a href="${row.evidence}" target="_blank">Open</a>` : '—';
    tr.innerHTML = `<td>${row.time || ''}</td><td>${row.camera || ''}</td><td>${row.worker_id || ''}</td><td>${row.violation_type || ''}</td><td>${evidence}</td>`;
    body.appendChild(tr);
  });
}

async function pollLogs() {
  try {
    const res = await fetch('/api/logs');
    const data = await res.json();
    if (data.ok) {
      updateStats(data.stats);
      updateLogs(data.logs);
    }
  } catch (e) {
    console.warn(e);
  }
}

function startPolling() {
  if (!logTimer) logTimer = setInterval(pollLogs, 1000);
}

function stopPolling() {
  if (logTimer) clearInterval(logTimer);
  logTimer = null;
}

function drawDonut(values) {
  const canvas = $('donutCanvas');
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const labels = ['No apron','No gloves','No hairnet','No mask','Phone'];
  const colors = ['#ffb020','#ff7a00','#ffcc00','#ff3d50','#2795ff'];
  const nums = labels.map(l => Number(values[l] || 0));
  const total = nums.reduce((a,b)=>a+b,0);
  const cx = 92, cy = 88, r = 62;
  if (!total) {
    ctx.strokeStyle = 'rgba(255,255,255,.12)'; ctx.lineWidth = 28; ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2); ctx.stroke();
    ctx.fillStyle = '#aab5c2'; ctx.font = '13px Arial'; ctx.fillText('No violations', 52, 94);
  } else {
    let start = -Math.PI/2;
    nums.forEach((n,i)=>{
      if (!n) return;
      const end = start + (n/total)*Math.PI*2;
      ctx.strokeStyle = colors[i]; ctx.lineWidth = 30; ctx.beginPath(); ctx.arc(cx, cy, r, start, end); ctx.stroke();
      start = end;
    });
  }
  labels.forEach((l,i)=>{
    const y = 32 + i*26;
    ctx.fillStyle = colors[i]; ctx.fillRect(205, y-10, 12, 12);
    ctx.fillStyle = '#cbd6e3'; ctx.font = '12px Arial'; ctx.fillText(`${l}: ${nums[i]}`, 224, y);
  });
}

function drawBars(values) {
  const canvas = $('barCanvas');
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const labels = ['PPE','Phone'];
  const ppe = (values['No apron']||0)+(values['No gloves']||0)+(values['No hairnet']||0)+(values['No mask']||0);
  const nums = [ppe, values['Phone']||0];
  const max = Math.max(1, ...nums);
  ctx.strokeStyle = 'rgba(255,255,255,.10)'; ctx.beginPath(); ctx.moveTo(44, 150); ctx.lineTo(390,150); ctx.stroke();
  nums.forEach((n,i)=>{
    const x = 100 + i*135;
    const h = (n/max)*105;
    ctx.fillStyle = i===0 ? '#ff3d50' : '#2795ff';
    ctx.fillRect(x, 150-h, 58, h);
    ctx.fillStyle = '#cbd6e3'; ctx.font = '13px Arial'; ctx.fillText(labels[i], x+8, 170);
    ctx.fillStyle = '#fff'; ctx.font = '15px Arial'; ctx.fillText(String(n), x+22, 145-h);
  });
}

$('imageInput')?.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  await fetch('/api/reset', {method:'POST'});
  const fd = new FormData(); fd.append('file', file);
  setStatus('Processing'); $('cam1Status').textContent = 'Image analysis';
  const res = await fetch('/api/image', { method: 'POST', body: fd });
  const data = await res.json();
  if (data.ok) {
    showCamImage(data.image); updateStats(data.stats); updateLogs(data.logs); setStatus('Ready', true);
  } else { alert(data.error || 'Image analysis failed'); setStatus('Ready', true); }
});

$('videoInput')?.addEventListener('change', (e) => {
  selectedVideoFile = e.target.files[0] || null;
  $('cam1Status').textContent = selectedVideoFile ? selectedVideoFile.name : 'Waiting for source';
});

$('runVideoBtn')?.addEventListener('click', async () => {
  if (!selectedVideoFile) { alert('Choose a video first.'); return; }
  stopWebcam();
  const fd = new FormData(); fd.append('file', selectedVideoFile);
  setStatus('Uploading');
  const res = await fetch('/api/video/upload', { method: 'POST', body: fd });
  const data = await res.json();
  if (!data.ok) { alert(data.error || 'Video upload failed'); return; }
  setStatus('Processing'); $('cam1Status').textContent = 'Uploaded video running';
  showCamImage('/api/video/stream?t=' + Date.now());
  startPolling();
});

async function startWebcam() {
  stopPolling();
  try {
    await fetch('/api/reset', {method:'POST'});
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    const video = $('hiddenWebcam');
    video.srcObject = webcamStream;
    await video.play();
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    setStatus('Processing'); $('cam1Status').textContent = 'Live webcam';
    webcamTimer = setInterval(async () => {
      // Do not queue multiple YOLO requests. This prevents browser/server backlog
      // and makes the live view feel much less laggy.
      if (webcamBusy || !video.videoWidth) return;
      webcamBusy = true;

      const maxWidth = 960;
      const scale = Math.min(1, maxWidth / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL('image/jpeg', 0.68);

      try {
        const res = await fetch('/api/frame', {
          method: 'POST',
          headers: {'Content-Type':'application/json'},
          body: JSON.stringify({image})
        });
        const data = await res.json();
        if (data.ok) { showCamImage(data.image); updateStats(data.stats); updateLogs(data.logs); }
      } catch (e) {
        console.warn(e);
      } finally {
        webcamBusy = false;
      }
    }, 120);
  } catch (e) {
    alert('Could not start webcam: ' + e.message);
    setStatus('Ready', true);
  }
}

function stopWebcam() {
  if (webcamTimer) clearInterval(webcamTimer);
  webcamTimer = null;
  webcamBusy = false;
  if (webcamStream) webcamStream.getTracks().forEach(t => t.stop());
  webcamStream = null;
}

$('webcamBtn')?.addEventListener('click', startWebcam);
$('stopBtn')?.addEventListener('click', async () => {
  stopWebcam(); stopPolling(); await fetch('/api/video/stop', {method:'POST'});
  setStatus('Ready', true); $('cam1Status').textContent = 'Stopped';
});
$('fullscreenBtn')?.addEventListener('click', () => {
  const card = $('cam1Card');
  if (card.requestFullscreen) card.requestFullscreen();
});

pollLogs();
setStatus('Ready', true);
