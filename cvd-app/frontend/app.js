// Demo mode when index.html is opened directly; real predictions when served by the backend.
const API_URL = location.protocol === "file:" ? "" : "/predict";
const CLASSES = ["Normal Person", "Abnormal Heartbeat", "History of MI", "MI"];
const LABELS = {"Normal Person":"Normal","Abnormal Heartbeat":"Abnormal heartbeat","History of MI":"History of heart attack (MI)","MI":"Heart attack (MI)"};
const $ = id => document.getElementById(id);
let file = null, run = 0;

function reset(title, note) {
  $("result").textContent = title;
  $("note").textContent = note;
}

function pick(f) {
  if (!f) return;
  run++; // ignore any reply still on its way for the old image
  const ok = ["image/jpeg", "image/png"].includes(f.type);
  file = ok ? f : null;
  $("go").disabled = !ok;
  $("go").textContent = "Analyze ECG";
  $("preview").hidden = !ok;
  $("hint").hidden = ok;
  if (ok) {
    URL.revokeObjectURL($("preview").src);
    $("preview").src = URL.createObjectURL(f);
    reset("Ready to analyze", f.name);
  } else reset("File not supported", "Choose a JPG or PNG image.");
}

function show(probs) {
  const sorted = CLASSES.map(c => [c, Number(probs[c])]).sort((a, b) => b[1] - a[1]);
  if (sorted.some(([, p]) => !Number.isFinite(p))) throw new Error("Unexpected reply from the server.");
  $("result").textContent = LABELS[sorted[0][0]];
  $("note").textContent = API_URL ? "This is not a diagnosis. Please consult a cardiologist." : "Demo result only. Your image was not analyzed.";
}

async function analyze() {
  const mine = ++run;
  $("go").disabled = true;
  $("go").textContent = "Analyzing…";
  reset("Analyzing…", "This can take a few seconds.");
  try {
    let probs = {"Normal Person":.82,"Abnormal Heartbeat":.11,"History of MI":.05,"MI":.02};
    if (API_URL) {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch(API_URL, {method: "POST", body});
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Server error " + res.status + ".");
      probs = (await res.json()).probabilities;
    }
    if (mine === run) show(probs);
  } catch (e) {
    if (mine === run) reset("Could not analyze", e.message + " Fix this, then try again.");
  }
  if (mine === run) {
    $("go").disabled = false;
    $("go").textContent = "Analyze ECG";
  }
}

$("file").onchange = e => pick(e.target.files[0]);
$("go").onclick = analyze;
const drop = $("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); pick(e.dataTransfer.files[0]); };
