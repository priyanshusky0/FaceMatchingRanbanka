import { loadModels, getFile, analyse, matchPeople } from "./engine.js";

const $ = id => document.getElementById(id);
const DEMO = [["demo/original.mp4", "1 original.mp4"], ["demo/different-video-with-insert.mp4", "2 different video with insert.mp4"], ["demo/different-video.mp4", "3 different video.mp4"]];
let files = [], videos = [];
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const mmss = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function add(list) {
  files.push(...list);
  $("chosen").replaceChildren(...files.map((f, i) => {
    const li = el("li"), d = el("div"), b = el("button", "", "Remove");
    b.setAttribute("aria-label", `Remove ${f.name}`);
    b.onclick = () => { files.splice(i, 1); add([]); };
    d.append(el("span", "", f.name), b); li.append(d); return li;
  }));
  $("go").disabled = files.length < 2; $("note").textContent = "";
}
$("files").onchange = e => { add(e.target.files); e.target.value = ""; };
$("drop").ondragover = e => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = e => { e.preventDefault(); $("drop").classList.remove("over"); add(e.dataTransfer.files); };
$("go").onclick = () => run(files.map(f => ({ name: f.name, url: URL.createObjectURL(f), own: true })));
$("demo").onclick = async () => {
  $("demo").disabled = true; $("demo").textContent = "Loading the demo videos…"; $("note").textContent = "";
  try {
    const clips = await Promise.all(DEMO.map(async ([path, name], i) =>
      ({ name, url: URL.createObjectURL(new Blob([await getFile(path, i)], { type: "video/mp4" })), own: true })));
    $("demoinfo").hidden = false; run(clips);
  } catch { $("note").textContent = "The demo videos could not be loaded. Check the connection and try again."; }
  $("demo").disabled = false; $("demo").textContent = "Try it with the demo videos";
};

async function run(list) {
  videos = list; $("pick").hidden = true; $("work").hidden = false; $("state").textContent = "Loading the face models";
  const rows = videos.map(v => {
    const li = el("li"), d = el("div"), msg = el("span", "soft", "Waiting"), bar = el("progress");
    bar.max = 1; bar.value = 0; bar.hidden = true; bar.setAttribute("aria-label", v.name);
    d.append(el("span", "", v.name), msg); li.append(d, bar); return { li, msg, bar };
  });
  $("videos").replaceChildren(...rows.map(r => r.li));
  try {
    $("model").hidden = false;
    await loadModels(f => {
      $("model").value = f;
      $("state").textContent = f < 1 ? `Downloading the face model: ${Math.round(48 * f)} of 48 MB. Only needed the first time.` : "Starting the face models";
    });
    $("model").hidden = true;
  } catch (e) { reset(`The face models could not be loaded. ${e.message}`); return; }
  $("state").textContent = "Looking for faces. Keep this tab open.";
  const people = [];
  let good = 0;
  for (const [i, v] of videos.entries()) {
    const { msg, bar } = rows[i]; bar.hidden = false;
    try {
      const r = await analyse(v.url, i, f => { bar.value = f; msg.textContent = `${Math.round(100 * f)}%`; });
      people.push(...r.people); good++;
      msg.textContent = r.people.length ? `${r.people.length} ${r.people.length === 1 ? "person" : "people"} with a clear face` : "No clear face found";
    } catch (e) { msg.textContent = e.message; msg.className = "bad"; }
    bar.hidden = true;
  }
  $("state").textContent = "Finished";
  show(people, matchPeople(people), good);
}

function card(p) {
  const v = videos[p.video], b = el("button", "person"), img = el("img");
  img.src = p.thumb; img.alt = `Face in ${v.name}`;
  b.append(img, el("span", "", `${v.name}, ${mmss(p.first)} to ${mmss(p.last)}`));
  b.onclick = () => { const pl = $("player"); pl.onloadedmetadata = () => { pl.currentTime = p.seek; }; pl.src = v.url; $("dlg").showModal(); };
  return b;
}
function show(people, groups, good) {
  const n = groups.length;
  $("count").textContent = good < 2 ? "At least two videos must be readable to compare them" : n === 0 ? "No one was matched across these videos"
    : n === 1 ? "1 person appears in more than one video" : `${n} people appear in more than one video`;
  $("groups").replaceChildren(...groups.map((g, i) => {
    const box = el("div", "group"), d = el("div", "people"), a = String(Math.floor(g.min)), z = String(Math.floor(g.max));
    d.append(...g.members.map(m => card(people[m])));
    box.append(el("h3", "", `Person ${i + 1}: ${g.videos} videos, match score ${a === z ? z : `${a} to ${z}`} of 100`), d); return box;
  }));
  const used = new Set(groups.flatMap(g => g.members)), rest = people.filter((_, i) => !used.has(i));
  $("rest").hidden = !rest.length; $("rest").querySelector("summary").textContent = `Not matched to another video (${rest.length})`;
  $("rest").querySelector("div").replaceChildren(...rest.map(card));
  $("out").hidden = false;
  window.lastResult = { groups, people: people.map(({ thumb, vec, ...p }) => p) };
}
function reset(message = "") {
  for (const v of videos) if (v.own) URL.revokeObjectURL(v.url);
  videos = []; files = []; add([]); $("note").textContent = message;
  $("pick").hidden = false; for (const id of ["work", "out", "demoinfo", "model"]) $(id).hidden = true;
}
$("again").onclick = () => reset();
$("close").onclick = () => $("dlg").close();
$("dlg").onclose = () => { const p = $("player"); p.pause(); p.removeAttribute("src"); p.load(); };
