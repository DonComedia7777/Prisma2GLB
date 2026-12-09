// Motor de conversión: ejecuta prisma2glb.py (Python) dentro del navegador con Pyodide.
// Todo ocurre en el dispositivo: el proyecto no se sube a ningún servidor.
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
importScripts(PYODIDE_URL + "pyodide.js");

let pyodide = null;
const post = (type, data) => self.postMessage(Object.assign({ type }, data || {}));

async function init() {
  try {
    post("status", { text: "Descargando el motor de Python (la primera vez tarda un poco)…" });
    pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
    post("status", { text: "Cargando el convertidor…" });
    const resp = await fetch("prisma2glb.py?v=" + Date.now());
    if (!resp.ok) throw new Error("No se pudo cargar prisma2glb.py (" + resp.status + ")");
    pyodide.FS.writeFile("/prisma2glb.py", await resp.text());
    pyodide.runPython(`
import sys, json
sys.path.insert(0, "/")
import prisma2glb as P
import js
def _log(msg):
    js.postMessage(json.dumps({"type": "log", "text": str(msg)}))
def run(path, out, lights, cameras, animations, textures):
    return json.dumps(P.convert_all(path, out, lights, False, 60.0, False, False, _log,
        cameras=cameras, animations=animations, textures=textures, fmt="glb"))
`);
    post("ready");
  } catch (e) {
    post("fatal", { text: String(e && e.message || e) });
  }
}

function rmrf(path) {
  try {
    for (const n of pyodide.FS.readdir(path)) {
      if (n === "." || n === "..") continue;
      const p = path + "/" + n;
      const st = pyodide.FS.stat(p);
      if (pyodide.FS.isDir(st.mode)) { rmrf(p); pyodide.FS.rmdir(p); } else pyodide.FS.unlink(p);
    }
  } catch (e) {}
}

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type !== "convert") return;
  try {
    const ext = (m.name.match(/\.[A-Za-z0-9]+$/) || [".prisma"])[0].toLowerCase();
    try { pyodide.FS.mkdir("/work"); } catch (e) {}
    rmrf("/work");
    pyodide.FS.mkdir("/work/out");
    pyodide.FS.writeFile("/work/proyecto" + ext, new Uint8Array(m.buffer));
    const run = pyodide.globals.get("run");
    const res = JSON.parse(run("/work/proyecto" + ext, "/work/out/proyecto.glb",
      !!m.lights, !!m.cameras, !!m.animations, !!m.textures));
    run.destroy();
    const base = m.name.replace(/\.[^.]+$/, "") || "modelo";
    const files = res.map((p) => {
      const data = pyodide.FS.readFile(p);
      const nm = p.split("/").pop().replace(/^proyecto/, base);
      return { name: nm, data };
    });
    self.postMessage({ type: "done", files }, files.map((f) => f.data.buffer));
    rmrf("/work");
  } catch (e) {
    post("error", { text: String(e && e.message || e).split("\n").slice(-6).join("\n") });
  }
};

init();
