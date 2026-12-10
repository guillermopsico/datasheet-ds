#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ds - buscador/comparador DETERMINISTA de datasheets PDF.

No genera texto: extrae con pdftotext y recupera pasajes REALES por similitud
de embeddings (nomic-embed-text, 768d). Cada resultado trae archivo + pagina.
Mismo query -> mismo resultado. Cero alucinacion (no hay LLM generativo).

Embeddings: llama-embedding de Termux (Vulkan GPU por defecto; nomic pesa 84 MB,
no dispara lmkd como el bge-m3). Indexa UN PDF por vez, en lotes, para no OOM.

Uso:
  ds index <pdf-o-carpeta> [--mod NOMBRE] [--cpu]
  ds buscar "pregunta" [-k 5] [--mod NOMBRE] [--cpu]
  ds comparar "feature" mod1 mod2 [...] [--cpu]
  ds list
  ds borrar <mod>
"""
import os, sys, re, sqlite3, subprocess, json, hashlib, tempfile, argparse
import numpy as np

HOME   = os.path.expanduser("~")          # portable: proot (/root) o Termux (~)
BASE   = os.path.join(HOME, "datasheet-ds")
DB     = os.path.join(BASE, "index.db")
TPREF  = "/data/data/com.termux/files/usr"           # Termux usr
MODEL  = "/data/data/com.termux/files/home/Models/nomic-embed-text-v1.5.Q4_K_M.gguf"
LEMB   = os.path.join(TPREF, "bin", "llama-embedding")
BATCH  = 48          # lineas por carga de llama-embedding
DIM    = 768
# Carpeta por defecto de datasheets (Android Downloads, visible desde el proot).
DEFDIR = os.environ.get("DS_DIR", "/sdcard/Download/datasheet")
os.makedirs(BASE, exist_ok=True)

# ---------- DB ----------
def db():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS chunks(
        id INTEGER PRIMARY KEY, module TEXT, file TEXT, sha TEXT,
        page INTEGER, text TEXT, vec BLOB)""")
    c.execute("CREATE INDEX IF NOT EXISTS i_mod ON chunks(module)")
    c.execute("CREATE INDEX IF NOT EXISTS i_sha ON chunks(sha)")
    return c

# ---------- PDF ----------
def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()

def pdf_pages(path):
    """Lista de (pagina, texto) usando pdftotext -layout, split por form-feed."""
    out = subprocess.run(["pdftotext", "-layout", path, "-"],
                         capture_output=True, timeout=300)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode("utf-8", "replace")[:200])
    txt = out.stdout.decode("utf-8", "replace")
    return [(i + 1, p) for i, p in enumerate(txt.split("\x0c"))]

def chunk(text, size=900, overlap=150):
    text = re.sub(r"[ \t]+", " ", text)
    paras, buf = [], ""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            if buf:
                paras.append(buf); buf = ""
            continue
        buf = (buf + " " + line).strip()
        if len(buf) >= size:
            paras.append(buf); buf = buf[-overlap:]
    if buf.strip():
        paras.append(buf)
    return [p for p in paras if len(p) > 25]

# ---------- embeddings ----------
def _oneline(s):
    return re.sub(r"\s+", " ", s).strip()[:1600]

def embed(texts, prefix, gpu=True):
    """Devuelve np.array (N, DIM) L2-normalizado. prefix: search_document/search_query."""
    vecs = []
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env.update(HOME="/data/data/com.termux/files/home", PREFIX=TPREF,
               PATH=os.path.join(TPREF, "bin") + ":" + env.get("PATH", ""),
               TMPDIR=os.path.join(TPREF, "tmp"))
    if gpu:
        env["GGML_VK_VISIBLE_DEVICES"] = "0"
    ngl = "99" if gpu else "0"
    for i in range(0, len(texts), BATCH):
        part = texts[i:i + BATCH]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         dir=env["TMPDIR"]) as fh:
            for t in part:
                fh.write(f"{prefix}: {_oneline(t)}\n")
            fn = fh.name
        try:
            r = subprocess.run([LEMB, "-m", MODEL, "-ngl", ngl, "-f", fn,
                                "--embd-output-format", "array"],
                               capture_output=True, timeout=600, env=env)
            arr = json.loads(r.stdout.decode("utf-8", "replace"))
        finally:
            os.unlink(fn)
        for v in arr:
            vecs.append(v)
    m = np.asarray(vecs, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n

# ---------- comandos ----------
def cmd_index(a):
    path = a.target
    files = []
    if os.path.isdir(path):
        for root, _, fs in os.walk(path):
            files += [os.path.join(root, f) for f in fs if f.lower().endswith(".pdf")]
    else:
        files = [path]
    if not files:
        print("No hay PDFs en", path); return
    c = db()
    for f in sorted(files):
        s = sha1(f)
        if c.execute("SELECT 1 FROM chunks WHERE sha=? LIMIT 1", (s,)).fetchone():
            print(f"  (ya indexado) {os.path.basename(f)}"); continue
        stem = re.sub(r"\.pdf$", "", os.path.basename(f), flags=re.I)
        stem = re.sub(r"[_\- ]?datasheet$", "", stem, flags=re.I)
        mod = a.mod or stem
        print(f"Indexando {os.path.basename(f)} -> modulo '{mod}' ...", flush=True)
        rows = []
        for page, ptext in pdf_pages(f):
            for ch in chunk(ptext):
                rows.append((page, ch))
        if not rows:
            print("  sin texto (¿PDF escaneado? haría falta OCR)"); continue
        vs = embed([r[1] for r in rows], "search_document", gpu=not a.cpu)
        c.executemany("INSERT INTO chunks(module,file,sha,page,text,vec) VALUES(?,?,?,?,?,?)",
                      [(mod, f, s, p, t, v.astype(np.float32).tobytes())
                       for (p, t), v in zip(rows, vs)])
        c.commit()
        print(f"  {len(rows)} pasajes, {rows[-1][0]} páginas. OK")
    c.close()

def _load(c, mod=None):
    q = "SELECT module,file,page,text,vec FROM chunks"
    args = ()
    if mod:
        q += " WHERE module=?"; args = (mod,)
    rows = c.execute(q, args).fetchall()
    if not rows:
        return None, None
    mats = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
    return rows, mats

def _search(c, query, k, gpu, mod=None):
    rows, mats = _load(c, mod)
    if rows is None:
        return []
    qv = embed([query], "search_query", gpu=gpu)[0]
    sims = mats @ qv
    idx = np.argsort(-sims)[:k]
    return [(float(sims[i]), rows[i]) for i in idx]

def cmd_buscar(a):
    c = db()
    res = _search(c, a.query, a.k, not a.cpu, a.mod)
    c.close()
    if not res:
        print("Sin resultados (¿indexaste algo? 'ds list')"); return
    print(f"\n🔎 {a.query}\n" + "=" * 60)
    for sim, (mod, f, page, text, _) in res:
        print(f"\n[{sim:.3f}] {mod}  ·  pág {page}")
        print("  " + _oneline(text)[:400])
    print()

def cmd_comparar(a):
    c = db()
    mods = a.mods
    print(f"\n⚖️  {a.feature}\n" + "=" * 60)
    for mod in mods:
        res = _search(c, a.feature, 1, not a.cpu, mod)
        if not res:
            print(f"\n■ {mod}: (no indexado o sin pasaje)"); continue
        sim, (_, _, page, text, _) = res[0]
        print(f"\n■ {mod}  (pág {page}, score {sim:.3f})")
        print("  " + _oneline(text)[:400])
    print()
    c.close()

def cmd_list(a):
    c = db()
    rows = c.execute("""SELECT module, COUNT(*), MAX(page), MIN(file)
                        FROM chunks GROUP BY module ORDER BY module""").fetchall()
    c.close()
    if not rows:
        print("Vacío. Indexá con: ds index <pdf-o-carpeta>"); return
    print(f"\n{'MÓDULO':28} {'PASAJES':>8} {'PÁGS':>6}  ARCHIVO")
    for mod, n, pg, f in rows:
        print(f"{mod[:28]:28} {n:>8} {pg:>6}  {os.path.basename(f)}")
    print()

def cmd_borrar(a):
    c = db()
    n = c.execute("DELETE FROM chunks WHERE module=?", (a.mod,)).rowcount
    c.commit(); c.close()
    print(f"Borrado '{a.mod}' ({n} pasajes)")

def main():
    p = argparse.ArgumentParser(prog="ds", description="Datasheets PDF deterministas")
    p.add_argument("--cpu", action="store_true", help="forzar CPU (default: GPU Vulkan)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index"); s.add_argument("target", nargs="?", default=DEFDIR); s.add_argument("--mod")
    s.set_defaults(fn=cmd_index)
    s = sub.add_parser("buscar"); s.add_argument("query"); s.add_argument("-k", type=int, default=5)
    s.add_argument("--mod"); s.set_defaults(fn=cmd_buscar)
    s = sub.add_parser("comparar"); s.add_argument("feature"); s.add_argument("mods", nargs="+")
    s.set_defaults(fn=cmd_comparar)
    s = sub.add_parser("list"); s.set_defaults(fn=cmd_list)
    s = sub.add_parser("borrar"); s.add_argument("mod"); s.set_defaults(fn=cmd_borrar)
    a = p.parse_args()
    a.fn(a)

if __name__ == "__main__":
    main()
