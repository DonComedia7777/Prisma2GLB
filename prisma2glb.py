#!/usr/bin/env python3
"""
prisma2glb.py - Convierte proyectos de Prisma 3D (.proj) a .glb (glTF 2.0 binario).

Sin dependencias externas (solo biblioteca estándar de Python 3.8+).

Uso:
    python prisma2glb.py                      # abre la interfaz gráfica
    python prisma2glb.py "Dr reflex.zip"                 # zip con el .proj y la carpeta res/
    python prisma2glb.py "Dr reflex/Dr reflex.proj"      # .proj suelto (res/ junto a él)
    python prisma2glb.py in.zip -o salida.glb --lights --include-reference --crease 60 --flat
    python prisma2glb.py in.zip -o salida.gltf           # glTF: .gltf + .bin + carpeta de texturas (o --format gltf)
    python prisma2glb.py in.zip --textures-only          # solo extrae las imágenes
    python prisma2glb.py in.zip -o modelo.blend          # .blend (requiere Blender; --blender RUTA si no lo encuentra)

Formato del .proj (deducido): es MessagePack plano con esta secuencia de valores:
    38, 32, 0, 0, [ cabecera[9], objetos[N], materiales[M], mallas[K] ]
  objeto   = [id, nombre, componentes, idPadre(-1 = raíz), flagA, flagB]
  componente = [tipo, [[campo, valorTexto, extra], ...]]
     tipos: PTransform (localPosition/localEulerAnglesHint/localScale en JSON),
            PMeshRenderer (pMesh, materials, isSkinned, skinBones), PBone, PLight
  material = [id, None, [[name,..],[color,..],[texture,..],[glossiness,..],[specular,..],[alpha,..],...]]
  malla    = [id, materialSlotPorCara[], verticesPorCara[], normalPorCara[],
              indices(esquinas)[], uv(esquinas)[], posiciones[], pesos[ [j0..j3,w0..w3] ],
              bindposes(matrices 4x4 column-major, o None)]
"""
import argparse, glob, io, json, math, os, re, shutil, struct, subprocess, sys, tempfile, zipfile
from urllib.parse import quote

# --------------------------------------------------------------------------
# Lector MessagePack mínimo
# --------------------------------------------------------------------------
class Ext:
    def __init__(self, t, d): self.t, self.d = t, d

def mp_dec(b, i=0):
    c = b[i]; i += 1
    if c <= 0x7f: return c, i
    if c >= 0xe0: return c - 256, i
    if 0x80 <= c <= 0x8f: return _map(b, i, c & 15)
    if 0x90 <= c <= 0x9f: return _arr(b, i, c & 15)
    if 0xa0 <= c <= 0xbf:
        n = c & 31; return b[i:i + n].decode('utf8', 'replace'), i + n
    if c == 0xc0: return None, i
    if c == 0xc2: return False, i
    if c == 0xc3: return True, i
    if c in (0xc4, 0xc5, 0xc6):
        w = {0xc4: 1, 0xc5: 2, 0xc6: 4}[c]; n = int.from_bytes(b[i:i + w], 'big'); i += w
        return bytes(b[i:i + n]), i + n
    if c in (0xc7, 0xc8, 0xc9):
        w = {0xc7: 1, 0xc8: 2, 0xc9: 4}[c]; n = int.from_bytes(b[i:i + w], 'big'); i += w
        t = struct.unpack('b', b[i:i + 1])[0]; i += 1
        return Ext(t, bytes(b[i:i + n])), i + n
    if c == 0xca: return struct.unpack('>f', b[i:i + 4])[0], i + 4
    if c == 0xcb: return struct.unpack('>d', b[i:i + 8])[0], i + 8
    if 0xcc <= c <= 0xcf:
        w = 1 << (c - 0xcc); return int.from_bytes(b[i:i + w], 'big'), i + w
    if 0xd0 <= c <= 0xd3:
        w = 1 << (c - 0xd0); return int.from_bytes(b[i:i + w], 'big', signed=True), i + w
    if 0xd4 <= c <= 0xd8:
        n = 1 << (c - 0xd4); t = struct.unpack('b', b[i:i + 1])[0]
        return Ext(t, bytes(b[i + 1:i + 1 + n])), i + 1 + n
    if c in (0xd9, 0xda, 0xdb):
        w = {0xd9: 1, 0xda: 2, 0xdb: 4}[c]; n = int.from_bytes(b[i:i + w], 'big'); i += w
        return b[i:i + n].decode('utf8', 'replace'), i + n
    if c in (0xdc, 0xdd):
        w = 2 if c == 0xdc else 4; return _arr(b, i + w, int.from_bytes(b[i:i + w], 'big'))
    if c in (0xde, 0xdf):
        w = 2 if c == 0xde else 4; return _map(b, i + w, int.from_bytes(b[i:i + w], 'big'))
    raise ValueError('byte MessagePack inválido %#x en %d' % (c, i - 1))

def _arr(b, i, n):
    o = []
    for _ in range(n):
        v, i = mp_dec(b, i); o.append(v)
    return o, i

def _map(b, i, n):
    o = []
    for _ in range(n):
        k, i = mp_dec(b, i); v, i = mp_dec(b, i); o.append((k, v))
    return o, i

# --------------------------------------------------------------------------
# Matemática (matrices 4x4 column-major, como Unity: m[col*4+row])
# --------------------------------------------------------------------------
def mat_mul(a, b):
    r = [0.0] * 16
    for c in range(4):
        for rr in range(4):
            r[c * 4 + rr] = sum(a[k * 4 + rr] * b[c * 4 + k] for k in range(4))
    return r

def mat_ident(): return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

def quat_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)

def euler_unity(x, y, z):
    """Orden de Unity: primero Z, luego X, luego Y (q = qY*qX*qZ)."""
    def q(axis, deg):
        h = math.radians(deg) / 2; s, c = math.sin(h), math.cos(h)
        return (s if axis == 0 else 0, s if axis == 1 else 0, s if axis == 2 else 0, c)
    return quat_mul(quat_mul(q(1, y), q(0, x)), q(2, z))

def trs_to_mat(t, q, s):
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
    r = [[1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
         [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
         [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)]]
    m = [0.0] * 16
    for c in range(3):
        for rr in range(3):
            m[c * 4 + rr] = r[rr][c] * s[c]
    m[12], m[13], m[14], m[15] = t[0], t[1], t[2], 1.0
    return m

def mat_inv(m):
    # inversa general 4x4 (Gauss-Jordan)
    a = [[m[c * 4 + r] for c in range(4)] + [1.0 if r == k else 0.0 for k in range(4)] for r in range(4)]
    for i in range(4):
        p = max(range(i, 4), key=lambda r: abs(a[r][i]))
        if abs(a[p][i]) < 1e-20: return mat_ident()
        a[i], a[p] = a[p], a[i]
        d = a[i][i]; a[i] = [v / d for v in a[i]]
        for r in range(4):
            if r != i:
                f = a[r][i]; a[r] = [a[r][k] - f * a[i][k] for k in range(8)]
    return [a[r][4 + c] for c in range(4) for r in range(4)]

def flipx_mat(m):
    """S*M*S con S=diag(-1,1,1,1): cambio de mano Unity (izq.) -> glTF (der.)."""
    r = list(m)
    for c in range(4):
        for rr in range(4):
            if (c == 0) != (rr == 0): r[c * 4 + rr] = -m[c * 4 + rr]
    return r

def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def norm(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 1.0, 0.0)

# --------------------------------------------------------------------------
# Lectura del proyecto
# --------------------------------------------------------------------------
def _zip_projects(z):
    return sorted(n for n in z.namelist() if n.lower().endswith('.proj') and not n.startswith('__MACOSX')
                  and not os.path.basename(n).startswith('._'))

def _open_archive(path):
    """Abre el zip; si no trae proyectos pero contiene un .prisma/.zip dentro, entra en ese."""
    if not zipfile.is_zipfile(path): return None
    z = zipfile.ZipFile(path)
    if _zip_projects(z): return z
    for n in z.namelist():
        if n.startswith('__MACOSX') or os.path.basename(n).startswith('._'): continue
        if n.lower().endswith(('.prisma', '.zip')):
            try:
                zz = zipfile.ZipFile(io.BytesIO(z.read(n)))
                if _zip_projects(zz): return zz
            except Exception: pass
    return z

def list_projects(path):
    """Proyectos que contiene el archivo (un zip puede traer varios)."""
    z = _open_archive(path)
    if z is not None: return _zip_projects(z)
    return [os.path.basename(path)]

def load_project(path, project=None):
    """Devuelve (bytes_del_proj, función leer_recurso(ruta_relativa)->bytes|None, nombre)."""
    z = _open_archive(path)
    if z is not None:
        projs = _zip_projects(z)
        if not projs: raise SystemExit('No hay ningún .proj dentro del zip.')
        pn = project if project in projs else projs[0]
        base = pn.rsplit('/', 1)[0] if '/' in pn else ''
        names = set(z.namelist())
        def read(rel):
            rel = rel.replace('\\', '/')
            while rel.startswith('./'): rel = rel[2:]
            for cand in (base + '/' + rel if base else rel, rel):
                if cand in names: return z.read(cand)
            return None
        name = os.path.splitext(os.path.basename(pn))[0]
        if name == 'project':      # formato nuevo: el nombre real está en .meta
            try: name = json.loads(read('.meta')).get('projectName') or name
            except Exception: name = os.path.splitext(os.path.basename(path))[0]
        return z.read(pn), read, name
    base = os.path.dirname(os.path.abspath(path))
    def read(rel):
        p = os.path.join(base, rel.replace('\\', '/'))
        return open(p, 'rb').read() if os.path.isfile(p) else None
    return open(path, 'rb').read(), read, os.path.splitext(os.path.basename(path))[0]

def _parse_v20(data, read_res, log):
    """Formato nuevo (versión 20): project.proj + content/<guid>.pobject, ids en texto (GUID)."""
    _, i = mp_dec(data, 3); v, _ = mp_dec(data, i)       # [cabecera, objetos raíz, materiales, [], x]
    header, proj_objs, mats = v[0], v[1], v[2]
    objs, meshes = [], []
    for po in proj_objs:
        raw = read_res('content/%s.pobject' % po[0]) if read_res else None
        if raw is None:
            log('  aviso: falta content/%s.pobject; se usa solo el objeto del proyecto' % po[0])
            objs.append(list(po)); continue
        _, i = mp_dec(raw, 3); c, _ = mp_dec(raw, i)     # [guidRaíz, objetos, mallas]
        for o in c[1]:
            o = list(o)
            if o[0] == po[0]:      # la raíz toma la transformación que tiene en la escena
                o[2] = [x for x in po[2] if x[0] == 'PTransform'] + [x for x in o[2] if x[0] != 'PTransform']
            objs.append(o)
        # malla nueva = malla vieja + 2 campos extra (6 y 7) antes de las posiciones
        for m in c[2]: meshes.append([m[0], m[1], m[2], m[3], m[4], m[5], m[8], m[9], m[10]])
    for o in objs:
        if o[3] is None: o[3] = -1
    return header, objs, mats, meshes

def parse_project(data, read_res=None, log=print):
    if data[:1] == b'\x14':
        try: return _parse_v20(data, read_res, log)
        except Exception as e: log('  aviso: no se pudo leer como formato nuevo (%s); se prueba el formato clásico' % e)
    i = 0; vals = []
    while len(vals) < 5 and i < len(data):
        v, i = mp_dec(data, i); vals.append(v)
    if len(vals) < 5 or not isinstance(vals[4], list) or len(vals[4]) < 4:
        raise SystemExit('El archivo no tiene la estructura esperada de Prisma 3D.')
    header, objs, mats, meshes = vals[4][:4]
    return header, objs, mats, meshes

def make_cylinder(seg, radius=0.5, height=2.0):
    """Cilindro primitivo (Primitives.PrimitiveCylinder), eje Y, medidas por defecto de Unity."""
    seg = seg or {}
    n = max(3, int(seg.get('x', 20) or 20)); hs = max(1, int(seg.get('y', 1) or 1))
    pos, idx, uv, cnt, fn = [], [], [], [], []
    for j in range(hs + 1):
        y = -height / 2 + height * j / hs
        for i in range(n):
            a = 2 * math.pi * i / n; pos.append((radius * math.cos(a), y, radius * math.sin(a)))
    def add(vs, uvs, outward):
        a, b, c = pos[vs[0]], pos[vs[1]], pos[vs[2]]
        cr = cross(sub(b, a), sub(c, a))
        if dot(cr, outward) < 0: vs, uvs, cr = vs[::-1], uvs[::-1], cross(sub(pos[vs[::-1][1]], pos[vs[::-1][0]]), sub(pos[vs[::-1][2]], pos[vs[::-1][0]]))
        cnt.append(len(vs)); fn.append(norm(cr)); idx.extend(vs); uv.extend(uvs)
    R = lambda i, j: j * n + (i % n)
    for j in range(hs):
        for i in range(n):
            vs = [R(i, j), R(i, j + 1), R(i + 1, j + 1), R(i + 1, j)]
            uvs = [(i / n, j / hs), (i / n, (j + 1) / hs), ((i + 1) / n, (j + 1) / hs), ((i + 1) / n, j / hs)]
            mid = ((pos[vs[0]][0] + pos[vs[2]][0]) / 2, 0.0, (pos[vs[0]][2] + pos[vs[2]][2]) / 2)
            add(vs, uvs, mid)
    for jr, sgn in ((hs, 1.0), (0, -1.0)):
        pos.append((0.0, sgn * height / 2, 0.0)); c = len(pos) - 1
        for i in range(n):
            vs = [c, R(i, jr), R(i + 1, jr)]
            uvs = [(0.5, 0.5), (0.5 + pos[R(i, jr)][0], 0.5 + pos[R(i, jr)][2]), (0.5 + pos[R(i + 1, jr)][0], 0.5 + pos[R(i + 1, jr)][2])]
            add(vs, uvs, (0.0, sgn, 0.0))
    return [None, [0] * len(cnt), cnt, fn, idx, uv, pos, [[0] * 4 + [0.0] * 4 for _ in pos], None]

def jget(s):
    try: return json.loads(s)
    except Exception: return None

# --------------------------------------------------------------------------
# Utilidades: registro, texturas, animaciones
# --------------------------------------------------------------------------
def _mk_log(log, verbose=True):
    if log is None:
        return (lambda *a: print(*a)) if verbose else (lambda *a: None)
    return lambda *a: log(' '.join(str(x) for x in a))

def _tex_folder(out):
    return os.path.splitext(out)[0] + '_texturas'

def write_textures(mats_raw, read_res, outdir, log):
    """Guarda como archivos las imágenes que usan los materiales. Devuelve cuántas guardó."""
    used, n = {}, 0
    for m in mats_raw:
        rel = {x[0]: x[1] for x in m[2]}.get('texture')
        if not rel or rel in used: continue
        blob = read_res(rel)
        if blob is None:
            log('  aviso: textura no encontrada:', rel); continue
        os.makedirs(outdir, exist_ok=True)
        name = os.path.basename(rel.replace('\\', '/')) or 'textura_%d.png' % n
        base, ext = os.path.splitext(name); k = 1
        while name in used.values():
            k += 1; name = '%s_%d%s' % (base, k, ext)
        with open(os.path.join(outdir, name), 'wb') as fp: fp.write(blob)
        used[rel] = name; n += 1
    return n

def export_textures_only(path, outdir, project=None, log=None, verbose=True):
    """Modo 'solo texturas': extrae las imágenes del proyecto sin generar el .glb."""
    data, read_res, pname = load_project(path, project)
    log = _mk_log(log, verbose)
    _, _, mats_raw, _ = parse_project(data, read_res, log)
    log('Proyecto: %s' % pname)
    n = write_textures(mats_raw, read_res, outdir, log)
    log('OK -> %s  (%d texturas)' % (outdir, n) if n else 'Este proyecto no tiene texturas que extraer.')
    return outdir

def extract_animations(objs, fps=30.0):
    """Lee keyframes guardados como JSON dentro de campos de componentes (position/rotation/scale).
    OJO: ningún proyecto de ejemplo traía animaciones, así que este formato NO está verificado."""
    tracks = {}
    def vec(v, fb):
        if isinstance(v, dict): return tuple(float(v.get(k, f)) for k, f in zip('xyz', fb))
        if isinstance(v, (list, tuple)) and len(v) >= 3: return tuple(float(x) for x in v[:3])
        return fb
    def quat(v):
        if isinstance(v, dict) and 'w' in v: q = (float(v['x']), float(v['y']), float(v['z']), float(v['w']))
        else: q = euler_unity(*vec(v, (0.0, 0.0, 0.0)))
        return [q[0], -q[1], -q[2], q[3]]
    def add(oid, prop, kf, raw):
        t = kf.get('time', kf.get('t', float(kf['frame']) / fps if 'frame' in kf else 0.0))
        if prop == 'translation': x, y, z = vec(raw, (0.0, 0.0, 0.0)); val = [-x, y, z]
        elif prop == 'rotation': val = quat(raw)
        else: val = list(vec(raw, (1.0, 1.0, 1.0)))
        tracks.setdefault(oid, {}).setdefault(prop, []).append((float(t), val))
    names = (('position', 'translation'), ('pos', 'translation'), ('translation', 'translation'),
             ('rotation', 'rotation'), ('rot', 'rotation'), ('euler', 'rotation'), ('scale', 'scale'))
    for oid, d in objs.items():
        for fields in d['comps'].values():
            for fname, fval in fields.items():
                if not any(k in fname.lower() for k in ('key', 'anim', 'curve', 'timeline', 'track')): continue
                p = jget(fval) if isinstance(fval, str) else None
                if isinstance(p, dict):
                    for pk, gp in names:
                        for kf in (p.get(pk) if isinstance(p.get(pk), list) else []):
                            if isinstance(kf, dict): add(oid, gp, kf, kf.get('value', kf.get('val', kf)))
                elif isinstance(p, list):
                    for kf in p:
                        if not isinstance(kf, dict): continue
                        for pk, gp in names:
                            if pk in kf: add(oid, gp, kf, kf[pk])
    for oid in tracks:
        for prop in tracks[oid]:
            seq, out = sorted(tracks[oid][prop], key=lambda x: x[0]), []
            for t, v in seq:
                if out and abs(out[-1][0] - t) < 1e-6: out[-1] = (t, v)
                else: out.append((t, v))
            tracks[oid][prop] = out
    return [{'name': 'PrismaAnimation', 'tracks': tracks}] if tracks else []

# --------------------------------------------------------------------------
# Conversión
# --------------------------------------------------------------------------
def convert(path, out, lights=False, include_reference=False, crease=60.0, flat=False, verbose=True, log=None, project=None,
            cameras=False, animations=True, embed_textures=True, save_textures=False, fmt='glb'):
    data, read_res, pname = load_project(path, project)
    log = _mk_log(log, verbose)
    fmt = 'gltf' if str(fmt).lower() == 'gltf' else 'glb'
    want = '.gltf' if fmt == 'gltf' else '.glb'
    if os.path.splitext(out)[1].lower() != want: out = os.path.splitext(out)[0] + want
    header, objs_raw, mats_raw, meshes_raw = parse_project(data, read_res, log)

    # ---- objetos
    objs = {}
    log('Proyecto: %s' % pname)
    for o in objs_raw:
        oid, name, comps, parent = o[0], o[1], o[2], o[3]
        d = {'id': oid, 'name': name, 'parent': parent, 'children': [], 'comps': {}}
        for ctype, fields in comps:
            d['comps'][ctype] = {f[0]: f[1] for f in fields}
        objs[oid] = d
    for d in objs.values():
        if d['parent'] in objs: objs[d['parent']]['children'].append(d['id'])

    def local_trs(d):
        t = d['comps'].get('PTransform', {})
        p = jget(t.get('localPosition', '')) or {'x': 0, 'y': 0, 'z': 0}
        e = jget(t.get('localEulerAnglesHint', '')) or {'x': 0, 'y': 0, 'z': 0}
        s = jget(t.get('localScale', '')) or {'x': 1, 'y': 1, 'z': 1}
        return (p['x'], p['y'], p['z']), euler_unity(e['x'], e['y'], e['z']), (s['x'], s['y'], s['z'])

    world = {}
    def get_world(oid):
        if oid in world: return world[oid]
        d = objs[oid]; t, q, s = local_trs(d); m = trs_to_mat(t, q, s)
        if d['parent'] in objs: m = mat_mul(get_world(d['parent']), m)
        world[oid] = m; return m

    # ---- qué objetos se exportan
    skip = set()
    if not include_reference:
        def mark(oid):
            skip.add(oid)
            for c in objs[oid]['children']: mark(c)
        for d in objs.values():
            if d['name'] == 'Preference': mark(d['id'])
    keep = [oid for oid in objs if oid not in skip]
    node_index = {oid: n for n, oid in enumerate(keep)}

    # ---- estructuras glTF
    buf = bytearray()
    views, accs, images, textures, samplers, gmats, gmeshes, gskins, gnodes = [], [], [], [], [], [], [], [], []

    def add_view(blob, target=None):
        while len(buf) % 4: buf.append(0)
        v = {'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(blob)}
        if target: v['target'] = target
        buf.extend(blob); views.append(v); return len(views) - 1

    def add_acc(blob, ctype, count, atype, target=None, minmax=None):
        a = {'bufferView': add_view(blob, target), 'componentType': ctype, 'count': count, 'type': atype}
        if minmax: a['min'], a['max'] = minmax
        accs.append(a); return len(accs) - 1

    # ---- materiales
    mat_by_id, tex_cache, ext_files = {}, {}, {}
    tex_dir = _tex_folder(out)
    def get_texture(rel):
        if rel in tex_cache: return tex_cache[rel]
        blob = read_res(rel); idx = None
        if blob is None: log('  aviso: textura no encontrada:', rel)
        else:
            mime = 'image/png' if blob[:4] == b'\x89PNG' else 'image/jpeg'
            if fmt == 'gltf':     # glTF: las imágenes van como archivos aparte
                name = os.path.basename(rel.replace('\\', '/')) or 'textura.png'
                base, ext = os.path.splitext(name); k = 1
                while name in ext_files:
                    k += 1; name = '%s_%d%s' % (base, k, ext)
                ext_files[name] = blob
                images.append({'uri': quote(os.path.basename(tex_dir)) + '/' + quote(name), 'mimeType': mime, 'name': name})
            else:
                images.append({'bufferView': add_view(blob), 'mimeType': mime, 'name': os.path.basename(rel)})
            if not samplers: samplers.append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497})
            textures.append({'source': len(images) - 1, 'sampler': 0}); idx = len(textures) - 1
        tex_cache[rel] = idx; return idx

    for m in mats_raw:
        mid, f = m[0], {x[0]: x[1] for x in m[2]}
        col = jget(f.get('color', '')) or {'r': 1, 'g': 1, 'b': 1, 'a': 1}
        try: alpha = float(f.get('alpha', 1))
        except Exception: alpha = 1.0
        try: gloss = float(f.get('glossiness', 0.1))
        except Exception: gloss = 0.1
        pbr = {'baseColorFactor': [col['r'], col['g'], col['b'], col.get('a', 1.0) * alpha],
               'metallicFactor': 0.0, 'roughnessFactor': max(0.0, min(1.0, 1.0 - gloss))}
        if f.get('texture') and embed_textures:
            ti = get_texture(f['texture'])
            if ti is not None: pbr['baseColorTexture'] = {'index': ti}
        g = {'name': '%s_%s' % (f.get('name', 'Material'), mid), 'pbrMetallicRoughness': pbr, 'doubleSided': False}
        if pbr['baseColorFactor'][3] < 0.999: g['alphaMode'] = 'BLEND'
        gmats.append(g); mat_by_id[mid] = len(gmats) - 1
    default_mat = None
    if save_textures and fmt == 'glb':
        nt = write_textures(mats_raw, read_res, _tex_folder(out), log)
        log('Texturas guardadas como imágenes: %d -> %s' % (nt, _tex_folder(out)))
    if not embed_textures: log('Texturas: no se incrustan en el GLB (solo colores de material)')

    meshes = {m[0]: m for m in meshes_raw}

    # ---- comprobación de orientación (normal almacenada vs. producto vectorial)
    agree = total = 0
    for m in meshes_raw:
        idx, pos, fn, cnt = m[4], m[6], m[3], m[2]
        o = 0
        for fi, n in enumerate(cnt):
            if n >= 3 and fi < len(fn):
                a, b, c = pos[idx[o]], pos[idx[o + 1]], pos[idx[o + 2]]
                cr = cross(sub(b, a), sub(c, a))
                if dot(cr, fn[fi]) != 0: total += 1; agree += dot(cr, fn[fi]) > 0
            o += n
    unity_winding = total == 0 or agree / total >= 0.5
    log('Orientación de caras: %d/%d caras coinciden con cross(b-a,c-a) -> %s' %
        (agree, total, 'sentido Unity (se invierte el orden al pasar a glTF)' if unity_winding
         else 'sentido contrario (no se invierte)'))

    # ---- generar mallas por renderer
    skinned_nodes = []   # (oid, mesh_index, skin_index)
    renderer_mesh = {}
    for oid in keep:
        d = objs[oid]; r = d['comps'].get('PMeshRenderer')
        if not r: continue
        mesh = meshes.get(jget(r.get('pMesh', '{}')).get('id') if jget(r.get('pMesh', '{}')) else None)
        if mesh is None:
            if 'Primitives.PrimitiveCylinder' in d['comps']:
                mesh = make_cylinder(jget(d['comps']['Primitives.PrimitiveCylinder'].get('Segments', '')))
            else:
                prim = [k for k in d['comps'] if k.startswith('Primitives.')]
                if prim: log('  aviso: primitiva no soportada (%s) en "%s"; se omite' % (prim[0], d['name']))
                continue
        mids = (jget(r.get('materials', '{}')) or {}).get('ids', [])
        _, slot, cnt, fnorm, idx, uv, pos, wts, bind = mesh
        # normales por esquina (suavizadas por ángulo de pliegue)
        faces, o = [], 0
        for n in cnt: faces.append(list(range(o, o + n))); o += n
        def corner_angle(a, b, c):   # ángulo en b
            v1, v2 = norm(sub(a, b)), norm(sub(c, b))
            return math.acos(max(-1.0, min(1.0, dot(v1, v2))))
        by_vert = {}
        for fi, fc in enumerate(faces):
            L = len(fc)
            for k, c in enumerate(fc):
                ang = corner_angle(pos[idx[fc[k - 1]]], pos[idx[c]], pos[idx[fc[(k + 1) % L]]]) if L >= 3 else 1.0
                by_vert.setdefault(idx[c], []).append((fi, ang))
        fn_n = [norm(tuple(n)) for n in fnorm]
        # normales suavizadas: promedio ponderado por el ángulo de cada cara en el vértice,
        # solo entre caras que difieren menos que el ángulo de pliegue
        cos_t = math.cos(math.radians(crease))
        corner_n = {}
        for fi, fc in enumerate(faces):
            for c in fc:
                if flat: corner_n[c] = fn_n[fi]; continue
                acc = [0.0, 0.0, 0.0]
                for fj, ang in by_vert[idx[c]]:
                    if dot(fn_n[fi], fn_n[fj]) >= cos_t:
                        for k in range(3): acc[k] += fn_n[fj][k] * ang
                corner_n[c] = norm(tuple(acc)) if any(acc) else fn_n[fi]
        # primitivas por slot de material
        prims = {}
        for fi, fc in enumerate(faces):
            s = slot[fi] if fi < len(slot) else 0
            prims.setdefault(s, []).append(fc)
        is_skin = r.get('isSkinned') == 'True' and bind is not None
        valid_bones, bone_remap = [], {}
        if is_skin:
            raw_bones = (jget(r.get('skinBones', '{}')) or {}).get('ids', [])
            for k, b in enumerate(raw_bones):
                if b in node_index and k < len(bind):
                    bone_remap[k] = len(valid_bones); valid_bones.append((k, b))
            if not valid_bones: is_skin = False
        gprims = []
        for s in sorted(prims):
            vmap, P, N, T, J, W, I = {}, [], [], [], [], [], []
            def vert(c):
                p = idx[c]; u = uv[c]; n = corner_n[c]
                key = (p, round(u[0], 6), round(u[1], 6), round(n[0], 4), round(n[1], 4), round(n[2], 4))
                if key in vmap: return vmap[key]
                vmap[key] = len(P)
                x, y, z = pos[p]; P.append((-x, y, z))                  # Unity -> glTF: x -> -x
                N.append((-n[0], n[1], n[2])); T.append((u[0], 1.0 - u[1]))  # v invertida
                if is_skin:
                    w = wts[p]; js, ws = [], []
                    for jj, wt in zip(w[:4], w[4:8]):
                        if wt > 1e-6 and int(jj) in bone_remap: js.append(bone_remap[int(jj)]); ws.append(float(wt))
                        else: js.append(0); ws.append(0.0)
                    tot = sum(ws)
                    if tot <= 1e-9: ws = [1.0, 0.0, 0.0, 0.0]; js = [0, 0, 0, 0]
                    else: ws = [v / tot for v in ws]
                    J.append(js); W.append(ws)
                return vmap[key]
            for fc in prims[s]:
                vs = [vert(c) for c in fc]
                for k in range(1, len(vs) - 1):
                    tri = [vs[0], vs[k], vs[k + 1]]
                    I.extend(tri[::-1] if unity_winding else tri)   # x invertida -> invertir giro
            if not I: continue
            mn = [min(p[k] for p in P) for k in range(3)]; mx = [max(p[k] for p in P) for k in range(3)]
            attrs = {
                'POSITION': add_acc(b''.join(struct.pack('<3f', *p) for p in P), 5126, len(P), 'VEC3', 34962, (mn, mx)),
                'NORMAL': add_acc(b''.join(struct.pack('<3f', *n) for n in N), 5126, len(N), 'VEC3', 34962),
                'TEXCOORD_0': add_acc(b''.join(struct.pack('<2f', *t) for t in T), 5126, len(T), 'VEC2', 34962)}
            if is_skin:
                attrs['JOINTS_0'] = add_acc(b''.join(struct.pack('<4H', *j) for j in J), 5123, len(J), 'VEC4', 34962)
                attrs['WEIGHTS_0'] = add_acc(b''.join(struct.pack('<4f', *w) for w in W), 5126, len(W), 'VEC4', 34962)
            ind = add_acc(struct.pack('<%dI' % len(I), *I), 5125, len(I), 'SCALAR', 34963)
            gp = {'attributes': attrs, 'indices': ind}
            mid = mids[s] if s < len(mids) else (mids[0] if mids else None)
            if mid in mat_by_id: gp['material'] = mat_by_id[mid]
            gprims.append(gp)
        if not gprims: continue
        gmeshes.append({'name': d['name'], 'primitives': gprims})
        mi = len(gmeshes) - 1; si = None
        if is_skin:
            ibm = b''.join(struct.pack('<16f', *flipx_mat(bind[k])) for k, _ in valid_bones)
            gskins.append({'joints': [node_index[b] for _, b in valid_bones], 'name': d['name'] + '_skin',
                           'inverseBindMatrices': add_acc(ibm, 5126, len(valid_bones), 'MAT4')})
            si = len(gskins) - 1
        renderer_mesh[oid] = (mi, si)

    # ---- nodos
    for oid in keep:
        d = objs[oid]; t, q, s = local_trs(d)
        n = {'name': d['name'], 'translation': [-t[0], t[1], t[2]], 'rotation': [q[0], -q[1], -q[2], q[3]], 'scale': list(s)}
        ch = [node_index[c] for c in d['children'] if c in node_index]
        if ch: n['children'] = ch
        gnodes.append(n)
    roots = [node_index[oid] for oid in keep if objs[oid]['parent'] not in node_index]

    # mallas con piel: nodo raíz con identidad (los bindposes ya incluyen la transformación del renderer)
    for oid, (mi, si) in renderer_mesh.items():
        if si is None: gnodes[node_index[oid]]['mesh'] = mi
        else:
            gnodes.append({'name': objs[oid]['name'], 'mesh': mi, 'skin': si}); roots.append(len(gnodes) - 1)

    skipped = {}
    for oid in keep:
        for ck in objs[oid]['comps']:
            if ck in ('PText3D', 'PSky') or (ck == 'PCamera' and not cameras) or ck.startswith('Primitives.') and ck != 'Primitives.PrimitiveCylinder':
                skipped[ck] = skipped.get(ck, 0) + 1
    for ck, n in skipped.items():
        if ck != 'PSky': log('  aviso: %d componente(s) %s no se exportan' % (n, ck))
    # luces opcionales
    ext_lights = []
    if lights:
        for oid in keep:
            L = objs[oid]['comps'].get('PLight')
            if not L: continue
            col = jget(L.get('color', '')) or {'r': 1, 'g': 1, 'b': 1}
            try: inten = float(L.get('intensity', 1))
            except Exception: inten = 1.0
            lt = str(L.get('lightType', 'Directional')).lower()
            ltype = 'point' if 'point' in lt else 'spot' if 'spot' in lt else 'directional'
            ld = {'type': ltype, 'color': [col['r'], col['g'], col['b']],
                  'intensity': inten * (3.0 if ltype == 'directional' else 10.0), 'name': objs[oid]['name']}
            try:
                if ltype != 'directional' and float(L.get('Range', 0)) > 0: ld['range'] = float(L['Range'])
                if ltype == 'spot':
                    outer = math.radians(max(1.0, min(179.0, float(L.get('Angle', 45)))) / 2)
                    ld['spot'] = {'innerConeAngle': outer * 0.75, 'outerConeAngle': outer}
            except Exception: pass
            ext_lights.append(ld)
            li = len(ext_lights) - 1
            # Unity apunta a +Z local; glTF a -Z: nodo hijo girado 180° en Y
            gnodes.append({'name': objs[oid]['name'] + '_light', 'rotation': [0, 1, 0, 0],
                           'extensions': {'KHR_lights_punctual': {'light': li}}})
            gnodes[node_index[oid]].setdefault('children', []).append(len(gnodes) - 1)

    # cámaras opcionales
    gcams = []
    if cameras:
        for oid in keep:
            C = objs[oid]['comps'].get('PCamera')
            if not C: continue
            def num(keys, default):
                for k in keys:
                    try: return float(C[k])
                    except Exception: pass
                return default
            fov = num(('fieldOfView', 'FieldOfView', 'fov'), 60.0)
            zn = max(0.001, num(('nearClipPlane', 'near', 'NearClip'), 0.1)); zf = num(('farClipPlane', 'far', 'FarClip'), 1000.0)
            gcams.append({'name': objs[oid]['name'], 'type': 'perspective',
                          'perspective': {'yfov': math.radians(max(1.0, min(175.0, fov))), 'znear': zn, 'zfar': max(zn + 1.0, zf)}})
            # igual que las luces: Unity mira hacia +Z y glTF hacia -Z
            gnodes.append({'name': objs[oid]['name'] + '_camera', 'rotation': [0, 1, 0, 0], 'camera': len(gcams) - 1})
            gnodes[node_index[oid]].setdefault('children', []).append(len(gnodes) - 1)
        log('Cámaras exportadas: %d' % len(gcams) if gcams else 'Cámaras: este proyecto no tiene ninguna')

    # animaciones opcionales
    ganims = []
    if animations:
        for clip in extract_animations({k: objs[k] for k in keep}):
            chans, samps = [], []
            for oid, props in clip['tracks'].items():
                if oid not in node_index: continue
                for prop, kfs in props.items():
                    ts = [k[0] for k in kfs]
                    tacc = add_acc(struct.pack('<%df' % len(ts), *ts), 5126, len(ts), 'SCALAR', minmax=([min(ts)], [max(ts)]))
                    n = 4 if prop == 'rotation' else 3
                    vacc = add_acc(b''.join(struct.pack('<%df' % n, *k[1]) for k in kfs), 5126, len(kfs), 'VEC%d' % n)
                    samps.append({'input': tacc, 'interpolation': 'LINEAR', 'output': vacc})
                    chans.append({'sampler': len(samps) - 1, 'target': {'node': node_index[oid], 'path': prop}})
            if chans: ganims.append({'name': clip['name'], 'channels': chans, 'samplers': samps})
        log('Animaciones exportadas: %d' % len(ganims) if ganims else 'Animaciones: este proyecto no tiene ninguna')

    while len(buf) % 4: buf.append(0)
    gltf = {'asset': {'version': '2.0', 'generator': 'prisma2glb'}, 'scene': 0,
            'scenes': [{'name': pname, 'nodes': roots}], 'nodes': gnodes, 'meshes': gmeshes,
            'materials': gmats, 'accessors': accs, 'bufferViews': views,
            'buffers': [{'byteLength': len(buf)}]}
    if gskins: gltf['skins'] = gskins
    if gcams: gltf['cameras'] = gcams
    if ganims: gltf['animations'] = ganims
    if images: gltf['images'] = images; gltf['textures'] = textures; gltf['samplers'] = samplers
    if ext_lights:
        gltf['extensions'] = {'KHR_lights_punctual': {'lights': ext_lights}}
        gltf['extensionsUsed'] = ['KHR_lights_punctual']

    if fmt == 'gltf':
        binname = os.path.splitext(os.path.basename(out))[0] + '.bin'
        gltf['buffers'][0]['uri'] = quote(binname)
        with open(out, 'w', encoding='utf8') as f: json.dump(gltf, f, indent=1)
        with open(os.path.join(os.path.dirname(os.path.abspath(out)), binname), 'wb') as f: f.write(bytes(buf))
        if ext_files:
            os.makedirs(tex_dir, exist_ok=True)
            for nm, blob in ext_files.items():
                with open(os.path.join(tex_dir, nm), 'wb') as f: f.write(blob)
        total_len = os.path.getsize(out) + len(buf) + sum(len(v) for v in ext_files.values())
        log('glTF: %s + %s%s' % (os.path.basename(out), binname, ' + carpeta %s/ (%d imágenes)' % (os.path.basename(tex_dir), len(ext_files)) if ext_files else ''))
    else:
        js = json.dumps(gltf, separators=(',', ':')).encode('utf8')
        js += b' ' * (-len(js) % 4)
        total_len = 12 + 8 + len(js) + 8 + len(buf)
        with open(out, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, total_len))
            f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
            f.write(struct.pack('<I4s', len(buf), b'BIN\x00')); f.write(bytes(buf))
    log('OK -> %s  (%d nodos, %d mallas, %d pieles, %d materiales, %d texturas, %.1f KB)' %
        (out, len(gnodes), len(gmeshes), len(gskins), len(gmats), len(images), total_len / 1024))

    return out

# --------------------------------------------------------------------------
# Exportación a .blend (usa Blender en segundo plano)
# --------------------------------------------------------------------------
_BLENDER_HELPER = """\
# Generado por prisma2glb: importa el GLB en Blender y guarda el .blend
import bpy, sys
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
src, dst = argv[0], argv[1]
for ob in list(bpy.data.objects):          # limpia la escena inicial (cubo, cámara, luz)
    bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.import_scene.gltf(filepath=src)
n = len(bpy.data.objects)
if n == 0:
    raise RuntimeError("La importación glTF no creó ningún objeto")
try:
    bpy.ops.file.pack_all()                # las texturas quedan dentro del .blend
except Exception as e:
    print("pack_all:", e)
bpy.ops.wm.save_as_mainfile(filepath=dst, compress=False)
print("PRISMA2BLEND_OK", n)
"""

def find_blender():
    """Busca el ejecutable de Blender (PATH y carpetas de instalación habituales). Devuelve la ruta o None."""
    p = shutil.which('blender') or shutil.which('blender.exe')
    if p: return p
    cands = []
    if sys.platform.startswith('win'):
        for env in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
            base = os.environ.get(env)
            if not base: continue
            cands += glob.glob(os.path.join(base, 'Blender Foundation', 'Blender*', 'blender.exe'))
            cands += glob.glob(os.path.join(base, 'Programs', 'Blender Foundation', 'Blender*', 'blender.exe'))
            cands += glob.glob(os.path.join(base, 'Steam', 'steamapps', 'common', 'Blender', 'blender.exe'))
    elif sys.platform == 'darwin':
        cands = glob.glob('/Applications/Blender*.app/Contents/MacOS/Blender')
    else:
        cands = ['/usr/bin/blender', '/usr/local/bin/blender', '/snap/bin/blender']
    cands = [c for c in cands if os.path.isfile(c)]
    cands.sort(key=lambda c: [int(n) for n in re.findall(r'\d+', c)], reverse=True)   # versión más nueva primero
    return cands[0] if cands else None

def convert_blend(path, out, lights=False, include_reference=False, crease=60.0, flat=False, verbose=True, log=None,
                  project=None, cameras=False, animations=True, embed_textures=True, blender=None):
    """Genera un .blend: convierte a GLB temporal y Blender (modo segundo plano) lo importa y lo guarda.
    Si no hay Blender, deja el .glb junto al destino para importarlo a mano."""
    log = _mk_log(log, verbose)
    if os.path.splitext(out)[1].lower() != '.blend': out = os.path.splitext(out)[0] + '.blend'
    exe = blender or find_blender()
    tmp = tempfile.mkdtemp(prefix='prisma2blend_')
    try:
        glb = os.path.join(tmp, 'modelo.glb')
        quiet = lambda m: None if str(m).startswith('OK ->') else log(m)
        convert(path, glb, lights, include_reference, crease, flat, verbose, quiet, project=project, cameras=cameras,
                animations=animations, embed_textures=embed_textures, save_textures=False, fmt='glb')
        if not exe or not os.path.isfile(exe):
            fallback = os.path.splitext(out)[0] + '.glb'
            shutil.copyfile(glb, fallback)
            log('aviso: no se encontró Blender, así que no se pudo crear el .blend. Se guardó el modelo como GLB: ' + fallback)
            log('       Ábrelo en Blender con Archivo > Importar > glTF 2.0, o indica la ruta de blender.exe y repite.')
            return fallback
        helper = os.path.join(tmp, 'helper.py')
        with open(helper, 'w', encoding='utf8') as f: f.write(_BLENDER_HELPER)
        log('Blender: ' + exe)
        log('Importando en Blender y guardando el .blend (puede tardar un poco)…')
        cmd = [exe, '-b', '--factory-startup', '--python-exit-code', '1', '--python', helper, '--', glb, os.path.abspath(out)]
        pr = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
                            timeout=900, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        text = pr.stdout or ''
        if pr.returncode != 0 or 'PRISMA2BLEND_OK' not in text or not os.path.isfile(out):
            log('Salida de Blender (últimas líneas):\n' + '\n'.join(text.splitlines()[-15:]))
            raise RuntimeError('Blender no pudo generar el .blend (código de salida %s).' % pr.returncode)
        log('OK -> %s  (%.1f MB, guardado por Blender)' % (out, os.path.getsize(out) / 1048576))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def convert_all(path, out, lights=False, include_reference=False, crease=60.0, flat=False, verbose=True, log=None,
                cameras=False, animations=True, textures=True, save_textures=False, textures_only=False, fmt='glb', blender=None):
    """Convierte todos los proyectos del archivo (un zip puede traer varios).
    Devuelve la lista de .glb (o de carpetas de texturas si textures_only)."""
    projs = list_projects(path)
    base, ext = os.path.splitext(out); res = []
    for pn in (projs if len(projs) > 1 else [None]):
        nm = os.path.splitext(os.path.basename(pn))[0] if pn else None
        o = '%s_%s%s' % (base, nm, ext) if pn else out
        if textures_only:
            res.append(export_textures_only(path, _tex_folder(o), pn, log, verbose))
        elif fmt == 'blend':
            res.append(convert_blend(path, o, lights, include_reference, crease, flat, verbose, log, project=pn,
                                     cameras=cameras, animations=animations, embed_textures=textures, blender=blender))
        else:
            res.append(convert(path, o, lights, include_reference, crease, flat, verbose, log, project=pn,
                               cameras=cameras, animations=animations, embed_textures=textures, save_textures=save_textures, fmt=fmt))
    return res

def _own_console():
    """True en Windows si la consola se abrió solo para este script (doble clic o arrastrar y soltar)."""
    try:
        import ctypes
        pids = (ctypes.c_uint * 4)()
        return ctypes.windll.kernel32.GetConsoleProcessList(pids, 4) <= 2
    except Exception:
        return False


# --------------------------------------------------------------------------
# Errores no controlados: se guardan en un archivo y se avisa con una ventana
# (en el .exe sin consola, de otro modo el error sería invisible)
def _crash_log_path():
    base = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
    for folder in (base, tempfile.gettempdir()):
        try:
            test = os.path.join(folder, 'Prisma2GLB_error.log')
            open(test, 'a', encoding='utf-8').close()
            return test
        except Exception:
            continue
    return None

def _report_crash(exc_type, exc, tb):
    import traceback, datetime
    text = ''.join(traceback.format_exception(exc_type, exc, tb))
    where = _crash_log_path()
    try:
        if where:
            with open(where, 'a', encoding='utf-8') as f:
                f.write('==== %s ====\n%s\n' % (datetime.datetime.now().isoformat(timespec='seconds'), text))
    except Exception:
        pass
    try: print(text, file=sys.stderr)
    except Exception: pass
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk(); r.withdraw()
        messagebox.showerror('Error inesperado',
            'Ocurrió un error no previsto:\n\n%s: %s\n\n%s' % (
                exc_type.__name__, exc,
                ('Se guardó el detalle en:\n' + where) if where else 'No se pudo guardar el detalle.'))
        r.destroy()
    except Exception:
        pass

def _install_crash_handler():
    import threading
    sys.excepthook = _report_crash
    try: threading.excepthook = lambda a: _report_crash(a.exc_type, a.exc_value, a.exc_traceback)
    except Exception: pass

def _pause():
    try: input('\nPulsa Enter para cerrar...')
    except Exception: pass

# --------------------------------------------------------------------------
# Interfaz gráfica (tkinter, incluido con Python en Windows)
# --------------------------------------------------------------------------
def _enable_dpi_awareness():
    """Windows: declara la app como compatible con pantallas de alta resolución.
    Sin esto, Windows escala la ventana como una imagen y todo se ve borroso."""
    if not sys.platform.startswith('win'): return
    try:
        import ctypes
        try: ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception: ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

def run_gui(initial=None):
    """Interfaz oscura para Prisma2GLB. La lógica de conversión permanece intacta."""
    import tkinter as tk
    import threading
    import queue
    import subprocess
    from tkinter import ttk, filedialog, messagebox

    # Paleta: grafito + verde pistache. Sin dependencias visuales externas.
    C = {
        "bg": "#111714",
        "surface": "#19221D",
        "surface2": "#202C25",
        "surface3": "#26362C",
        "border": "#34463A",
        "text": "#E8F0E9",
        "muted": "#9BAFA0",
        "accent": "#A7D477",
        "accent_hover": "#BCE895",
        "accent_dark": "#293D29",
        "success": "#A7D477",
        "warning": "#E8BE72",
        "error": "#F08B83",
        "terminal": "#0B100D",
        "blue": "#8DB8D8",
    }

    _enable_dpi_awareness()       # evita que Windows estire (y desenfoque) la ventana
    root = tk.Tk()
    root.report_callback_exception = lambda t, v, tb: _report_crash(t, v, tb)
    root.title("Prisma2GLB  |  Conversor de proyectos")
    root.configure(bg=C["bg"])
    try:
        scale = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
    except Exception:
        scale = 1.0

    def S(v):
        """Escala medidas en píxeles según el DPI de la pantalla."""
        if isinstance(v, (tuple, list)):
            return tuple(int(round(x * scale)) for x in v)
        return int(round(v * scale))

    try:
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    except Exception:
        sw, sh = S(1280), S(900)
    win_w, win_h = min(S(900), sw - S(60)), min(S(760), sh - S(110))
    root.geometry("%dx%d+%d+%d" % (win_w, win_h, max(0, (sw - win_w) // 2), max(0, (sh - win_h) // 2 - S(20))))
    root.minsize(S(640), S(420))
    try:                           # barra de título oscura en Windows 10/11
        import ctypes
        root.update()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4)
    except Exception:
        pass

    q = queue.Queue()
    B = lambda value: tk.BooleanVar(value=value)
    v_in = tk.StringVar(value=initial or "")
    v_out = tk.StringVar()
    v_mode = tk.StringVar(value="glb")
    v_fmt = tk.StringVar(value="glb")
    v_blender = tk.StringVar(value=find_blender() or "")
    v_lights, v_cams, v_anim = B(False), B(False), B(True)
    v_tex, v_savetex = B(True), B(False)
    v_ref, v_flat = B(False), B(False)
    v_crease = tk.DoubleVar(value=60.0)
    state = {"out": None, "running": False}

    def default_ext():
        return {"gltf": ".gltf", "blend": ".blend"}.get(v_fmt.get(), ".glb")

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", font=("Segoe UI", 9))
    style.configure("TFrame", background=C["bg"])
    style.configure("Card.TFrame", background=C["surface"])
    style.configure("TLabel", background=C["bg"], foreground=C["text"])
    style.configure("Muted.TLabel", background=C["bg"], foreground=C["muted"])
    style.configure("Card.TLabel", background=C["surface"], foreground=C["text"])
    style.configure("CardMuted.TLabel", background=C["surface"], foreground=C["muted"])
    style.configure("Title.TLabel", background=C["bg"], foreground=C["text"],
                    font=("Segoe UI Semibold", 17))
    style.configure("Section.TLabel", background=C["surface"], foreground=C["text"],
                    font=("Segoe UI Semibold", 10))
    style.configure("Eyebrow.TLabel", background=C["bg"], foreground=C["accent"],
                    font=("Segoe UI Semibold", 8))
    style.configure("TEntry", fieldbackground=C["terminal"], foreground=C["text"],
                    insertcolor=C["text"], bordercolor=C["border"], lightcolor=C["border"],
                    darkcolor=C["border"], padding=S(8))
    style.map("TEntry", bordercolor=[("focus", C["accent"])])
    style.configure("TButton", background=C["surface3"], foreground=C["text"],
                    borderwidth=0, padding=S((12, 8)), focusthickness=0)
    style.map("TButton", background=[("active", "#35483A"), ("disabled", C["surface"])],
              foreground=[("disabled", "#68776C")])
    style.configure("Accent.TButton", background=C["accent"], foreground="#142016",
                    font=("Segoe UI Semibold", 9), padding=S((18, 10)))
    style.map("Accent.TButton", background=[("active", C["accent_hover"]),
                                              ("disabled", "#52664C")],
              foreground=[("disabled", "#A9B6A6")])
    style.configure("TCheckbutton", background=C["surface"], foreground=C["text"],
                    indicatorcolor=C["terminal"], padding=S((2, 5)))
    style.map("TCheckbutton", background=[("active", C["surface"])],
              foreground=[("disabled", "#68776C")],
              indicatorcolor=[("selected", C["accent"]), ("!selected", C["terminal"])])
    style.configure("TRadiobutton", background=C["surface"], foreground=C["text"],
                    indicatorcolor=C["terminal"], padding=S((4, 7)))
    style.map("TRadiobutton", background=[("active", C["surface"])],
              indicatorcolor=[("selected", C["accent"]), ("!selected", C["terminal"])])
    style.configure("Horizontal.TProgressbar", troughcolor=C["surface2"],
                    background=C["accent"], bordercolor=C["surface2"],
                    lightcolor=C["accent"], darkcolor=C["accent"], thickness=S(7))
    style.configure("TScale", background=C["surface"], troughcolor=C["surface2"])

    def card(parent, padding=16):
        return tk.Frame(parent, bg=C["surface"], highlightthickness=1,
                        highlightbackground=C["border"], padx=S(padding), pady=S(padding))

    def section_heading(parent, title, subtitle=None):
        tk.Label(parent, text=title.upper(), bg=C["surface"], fg=C["text"],
                 font=("Segoe UI Semibold", 9)).pack(anchor="w")
        if subtitle:
            tk.Label(parent, text=subtitle, bg=C["surface"], fg=C["muted"],
                     font=("Segoe UI", 8)).pack(anchor="w", pady=S((3, 10)))
        else:
            tk.Frame(parent, bg=C["surface"], height=S(9)).pack()

    def make_path_row(parent, label, variable, button_text, command):
        tk.Label(parent, text=label, bg=C["surface"], fg=C["muted"],
                 font=("Segoe UI Semibold", 8)).pack(anchor="w", pady=S((8, 5)))
        row = tk.Frame(parent, bg=C["surface"])
        row.pack(fill="x")
        entry = ttk.Entry(row, textvariable=variable)
        entry.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text=button_text, command=command).pack(side="left", padx=S((8, 0)))
        return entry

    def write(message, kind=None):
        txt.configure(state="normal")
        if kind is None:
            low = message.lower()
            if "error" in low or "no se pudo" in low or "traceback" in low:
                kind = "error"
            elif "aviso" in low or "advertencia" in low:
                kind = "warning"
            elif message.startswith("OK") or message.startswith("Listo"):
                kind = "success"
            else:
                kind = "normal"
        txt.insert("end", message + "\n", kind)
        txt.see("end")
        txt.configure(state="disabled")

    def refresh_hint(*_):
        out = v_out.get().strip().strip('"')
        if v_mode.get() == "tex" and out:
            hint_var.set("Las imágenes se guardarán en: " + _tex_folder(out))
        elif v_mode.get() == "tex":
            hint_var.set("Se extraerán las imágenes encontradas en el proyecto.")
        elif v_fmt.get() == "blend":
            if v_blender.get().strip() and os.path.isfile(v_blender.get().strip().strip('"')):
                hint_var.set("Se genera un .blend usando Blender en segundo plano (puede tardar unos segundos).")
            else:
                hint_var.set("No se encontró Blender: indica su blender.exe o se guardará un .glb que Blender puede importar.")
        elif v_fmt.get() == "gltf":
            hint_var.set("glTF crea un .gltf, un .bin y una carpeta con las imágenes (todo debe quedarse junto).")
        else:
            hint_var.set("GLB empaqueta geometría, materiales y texturas en un solo archivo.")

    def pick_in():
        path = filedialog.askopenfilename(
            title="Seleccionar proyecto de Prisma 3D",
            filetypes=[("Proyectos Prisma 3D", "*.zip *.proj *.prisma"),
                       ("Todos los archivos", "*.*")]
        )
        if path:
            v_in.set(path)
            v_out.set(os.path.splitext(path)[0] + default_ext())
            state["out"] = None
            open_btn.configure(state="disabled")
            write("Archivo seleccionado: " + os.path.basename(path), "info")

    def pick_out():
        path = filedialog.asksaveasfilename(
            title="Guardar modelo convertido",
            defaultextension=default_ext(),
            filetypes={"gltf": [("glTF (.gltf + .bin)", "*.gltf")],
                       "blend": [("Blender", "*.blend")]}.get(v_fmt.get(), [("glTF binario", "*.glb")]),
            initialfile=os.path.basename(v_out.get() or "modelo" + default_ext())
        )
        if path:
            v_out.set(path)

    def pick_blender():
        path = filedialog.askopenfilename(
            title="Seleccionar blender.exe",
            filetypes=[("Blender", "blender.exe blender"), ("Todos los archivos", "*.*")])
        if path:
            v_blender.set(path)
            refresh_hint()

    # Encabezado
    # Pie fijo: progreso y botones siempre visibles aunque la ventana sea pequeña
    footer = tk.Frame(root, bg=C["bg"], padx=S(25), pady=S(10))
    footer.pack(side="bottom", fill="x")

    # Zona central desplazable (rueda del mouse o barra lateral)
    body = tk.Frame(root, bg=C["bg"])
    body.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(body, bg=C["bg"], highlightthickness=0, borderwidth=0)
    vscroll = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vscroll.set)
    canvas.pack(side="left", fill="both", expand=True)
    shell = tk.Frame(canvas, bg=C["bg"], padx=S(25), pady=S(12))
    shell_id = canvas.create_window((0, 0), window=shell, anchor="nw")

    def update_scroll(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))
        needs = shell.winfo_reqheight() > canvas.winfo_height()
        if needs and not vscroll.winfo_ismapped():
            vscroll.pack(side="right", fill="y")
        elif not needs and vscroll.winfo_ismapped():
            vscroll.pack_forget()
            canvas.yview_moveto(0)

    def fit_width(event):
        canvas.itemconfigure(shell_id, width=event.width)
        update_scroll()

    def on_wheel(event):
        if event.widget is txt:        # el registro se desplaza solo
            return
        if shell.winfo_reqheight() <= canvas.winfo_height():
            return
        step = -1 if (getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4) else 1
        canvas.yview_scroll(step * 2, "units")

    shell.bind("<Configure>", update_scroll)
    canvas.bind("<Configure>", fit_width)
    root.bind_all("<MouseWheel>", on_wheel)
    root.bind_all("<Button-4>", on_wheel)
    root.bind_all("<Button-5>", on_wheel)

    top = tk.Frame(shell, bg=C["bg"])
    top.pack(fill="x", pady=S((0, 10)))
    brand = tk.Frame(top, bg=C["bg"])
    brand.pack(side="left", fill="x", expand=True)
    tk.Label(brand, text="PRISMA 3D  /  HERRAMIENTA DE CONVERSIÓN", bg=C["bg"],
             fg=C["accent"], font=("Segoe UI Semibold", 8)).pack(anchor="w")
    ttk.Label(brand, text="Prisma2GLB", style="Title.TLabel").pack(anchor="w", pady=S((3, 0)))
    ttk.Label(brand, text="Convierte tus proyectos y conserva todo lo que el formato permita.",
              style="Muted.TLabel").pack(anchor="w", pady=S((2, 0)))
    version = tk.Frame(top, bg=C["surface2"], padx=S(12), pady=S(8),
                       highlightthickness=1, highlightbackground=C["border"])
    version.pack(side="right", anchor="ne", padx=S((12, 0)), pady=S(8))
    tk.Label(version, text="BUILD", bg=C["surface2"], fg=C["muted"],
             font=("Segoe UI Semibold", 7)).pack()
    tk.Label(version, text="0.9  •  BETA", bg=C["surface2"], fg=C["accent"],
             font=("Segoe UI Semibold", 9)).pack()

    # Archivo de entrada/salida
    files_card = card(shell, 12)
    files_card.pack(fill="x", pady=S((0, 9)))
    section_heading(files_card, "Archivos")
    make_path_row(files_card, "PROYECTO DE PRISMA 3D", v_in, "Examinar", pick_in)
    make_path_row(files_card, "GUARDAR RESULTADO EN", v_out, "Cambiar", pick_out)

    # Modo de trabajo
    mode_card = card(shell, 11)
    mode_card.pack(fill="x", pady=S((0, 9)))
    section_heading(mode_card, "Modo de trabajo")
    mode_row = tk.Frame(mode_card, bg=C["surface"])
    mode_row.pack(fill="x")
    ttk.Radiobutton(mode_row, text="Convertir modelo a GLB", variable=v_mode,
                    value="glb").pack(side="left", padx=S((0, 22)))
    ttk.Radiobutton(mode_row, text="Extraer solamente las texturas", variable=v_mode,
                    value="tex").pack(side="left")
    fmt_row = tk.Frame(mode_card, bg=C["surface"])
    fmt_row.pack(fill="x", pady=S((6, 0)))
    tk.Label(fmt_row, text="FORMATO DE SALIDA", bg=C["surface"], fg=C["muted"],
             font=("Segoe UI Semibold", 8)).pack(side="left", padx=S((0, 14)))
    fmt_w = [
        ttk.Radiobutton(fmt_row, text="GLB (un solo archivo)", variable=v_fmt, value="glb"),
        ttk.Radiobutton(fmt_row, text="glTF (.gltf + .bin + imágenes)", variable=v_fmt, value="gltf"),
        ttk.Radiobutton(fmt_row, text=".blend (usa Blender)", variable=v_fmt, value="blend"),
    ]
    fmt_w[0].pack(side="left", padx=S((0, 22)))
    fmt_w[1].pack(side="left", padx=S((0, 22)))
    fmt_w[2].pack(side="left")
    blender_row = tk.Frame(mode_card, bg=C["surface"])
    blender_row.pack(fill="x", pady=S((6, 0)))
    tk.Label(blender_row, text="RUTA DE BLENDER", bg=C["surface"], fg=C["muted"],
             font=("Segoe UI Semibold", 8)).pack(side="left", padx=S((0, 14)))
    blender_btn = ttk.Button(blender_row, text="Examinar", command=pick_blender)
    blender_btn.pack(side="right")
    blender_entry = ttk.Entry(blender_row, textvariable=v_blender)
    blender_entry.pack(side="left", fill="x", expand=True, padx=S((0, 8)))

    # Opciones en tres tarjetas
    options = tk.Frame(shell, bg=C["bg"])
    options.pack(fill="x", pady=S((0, 9)))
    for col in range(3):
        options.grid_columnconfigure(col, weight=1, uniform="options")
    scene_card = card(options, 10)
    scene_card.grid(row=0, column=0, sticky="nsew", padx=S((0, 6)))
    texture_card = card(options, 10)
    texture_card.grid(row=0, column=1, sticky="nsew", padx=S(3))
    geometry_card = card(options, 10)
    geometry_card.grid(row=0, column=2, sticky="nsew", padx=S((6, 0)))

    section_heading(scene_card, "Escena")
    section_heading(texture_card, "Texturas")
    section_heading(geometry_card, "Geometría")

    scene_w = [
        ttk.Checkbutton(scene_card, text="Exportar luces", variable=v_lights),
        ttk.Checkbutton(scene_card, text="Exportar cámaras", variable=v_cams),
        ttk.Checkbutton(scene_card, text="Exportar animaciones", variable=v_anim),
    ]
    tex_w = [
        ttk.Checkbutton(texture_card, text="Incluir texturas en el modelo", variable=v_tex),
        ttk.Checkbutton(texture_card, text="Guardar imágenes aparte", variable=v_savetex),
    ]
    geo_w = [
        ttk.Checkbutton(geometry_card, text="Planos de referencia", variable=v_ref),
        ttk.Checkbutton(geometry_card, text="Sombreado plano", variable=v_flat),
    ]
    for widget in scene_w + tex_w + geo_w:
        widget.pack(anchor="w", pady=S(2))

    tk.Frame(geometry_card, bg=C["border"], height=1).pack(fill="x", pady=S((9, 8)))
    crease_head = tk.Frame(geometry_card, bg=C["surface"])
    crease_head.pack(fill="x")
    tk.Label(crease_head, text="Suavizado de normales", bg=C["surface"],
             fg=C["muted"], font=("Segoe UI", 8)).pack(side="left")
    crease_value = tk.Label(crease_head, text="60°", bg=C["surface"],
                            fg=C["accent"], font=("Segoe UI Semibold", 9))
    crease_value.pack(side="right")
    crease_scale = ttk.Scale(
        geometry_card, from_=0, to=180, variable=v_crease,
        command=lambda value: crease_value.configure(text="%d°" % float(value))
    )
    crease_scale.pack(fill="x", pady=S((5, 0)))
    geo_w.append(crease_scale)

    hint_var = tk.StringVar()
    ttk.Label(shell, textvariable=hint_var, style="Muted.TLabel").pack(anchor="w", pady=S((0, 11)))

    # Registro
    log_card = card(shell, 12)
    log_card.pack(fill="both", expand=True)
    log_head = tk.Frame(log_card, bg=C["surface"])
    log_head.pack(fill="x", pady=S((0, 9)))
    tk.Label(log_head, text="REGISTRO DE PROCESO", bg=C["surface"], fg=C["text"],
             font=("Segoe UI Semibold", 9)).pack(side="left")
    tk.Label(log_head, text="DIAGNÓSTICO EN VIVO", bg=C["surface"], fg=C["accent"],
             font=("Segoe UI Semibold", 7)).pack(side="right")

    terminal_wrap = tk.Frame(log_card, bg=C["terminal"],
                             highlightthickness=1, highlightbackground=C["border"])
    terminal_wrap.pack(fill="both", expand=True)
    txt = tk.Text(terminal_wrap, height=6, wrap="word", state="disabled",
                  bg=C["terminal"], fg=C["text"], insertbackground=C["text"],
                  selectbackground=C["accent_dark"], relief="flat", borderwidth=0,
                  padx=S(12), pady=S(10), font=("Consolas", 9))
    txt.pack(side="left", fill="both", expand=True)
    scroll = ttk.Scrollbar(terminal_wrap, command=txt.yview)
    scroll.pack(side="right", fill="y")
    txt.configure(yscrollcommand=scroll.set)
    txt.tag_configure("normal", foreground="#D3DED5")
    txt.tag_configure("info", foreground=C["blue"])
    txt.tag_configure("success", foreground=C["success"])
    txt.tag_configure("warning", foreground=C["warning"])
    txt.tag_configure("error", foreground=C["error"])
    write("Prisma2GLB iniciado. Esperando un proyecto…", "info")
    write("Los mensajes de compatibilidad aparecerán aquí.", "normal")

    # Pie, progreso y acciones
    status_line = tk.Frame(footer, bg=C["bg"])
    status_line.pack(fill="x", pady=S((0, 7)))
    status_dot = tk.Label(status_line, text="●", bg=C["bg"], fg=C["muted"],
                          font=("Segoe UI", 9))
    status_dot.pack(side="left")
    status_var = tk.StringVar(value="En espera")
    tk.Label(status_line, textvariable=status_var, bg=C["bg"], fg=C["muted"],
             font=("Segoe UI", 8)).pack(side="left", padx=S((6, 0)))
    progress = ttk.Progressbar(footer, mode="indeterminate",
                                style="Horizontal.TProgressbar")
    progress.pack(fill="x", pady=S((0, 10)))

    actions = tk.Frame(footer, bg=C["bg"])
    actions.pack(fill="x")
    open_btn = ttk.Button(actions, text="Abrir ubicación", state="disabled")
    open_btn.pack(side="left")
    go_btn = ttk.Button(actions, text="Convertir proyecto", style="Accent.TButton")
    go_btn.pack(side="right")

    def set_mode(*_):
        tex_only = v_mode.get() == "tex"
        for widget in scene_w + geo_w + tex_w + fmt_w:
            widget.state(["disabled"] if tex_only else ["!disabled"])
        # en glTF las imágenes ya van como archivos aparte
        tex_w[1].state(["disabled"] if (tex_only or v_fmt.get() != "glb") else ["!disabled"])
        is_blend = v_fmt.get() == "blend" and not tex_only
        blender_entry.state(["!disabled"] if is_blend else ["disabled"])
        blender_btn.state(["!disabled"] if is_blend else ["disabled"])
        cur = v_out.get().strip().strip('"')
        base, ext = os.path.splitext(cur)
        if cur and ext.lower() in (".glb", ".gltf", ".blend") and ext.lower() != default_ext():
            v_out.set(base + default_ext())
        go_btn.configure(text="Extraer texturas" if tex_only else "Convertir proyecto")
        refresh_hint()

    v_mode.trace_add("write", set_mode)
    v_fmt.trace_add("write", set_mode)
    v_out.trace_add("write", refresh_hint)

    def open_folder():
        if not state["out"]:
            return
        path = os.path.abspath(state["out"])
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as exc:
            messagebox.showerror("No se pudo abrir la ubicación", str(exc))

    open_btn.configure(command=open_folder)

    def work(args, kwargs):
        try:
            outputs = convert_all(*args, log=lambda message: q.put(("log", message)), **kwargs)
            q.put(("done", outputs))
        except SystemExit as exc:
            q.put(("err", str(exc) or "El proyecto no pudo procesarse."))
        except Exception as exc:
            import traceback
            q.put(("log", traceback.format_exc()))
            q.put(("err", "%s: %s" % (type(exc).__name__, exc)))

    def go():
        if state["running"]:
            return
        path = v_in.get().strip().strip('"')
        if not path or not os.path.isfile(path):
            messagebox.showwarning("Falta el proyecto",
                                   "Selecciona un archivo .zip, .proj o .prisma válido.")
            return

        output = v_out.get().strip().strip('"') or os.path.splitext(path)[0] + default_ext()
        v_out.set(output)
        state["running"] = True
        state["out"] = None
        go_btn.configure(state="disabled")
        open_btn.configure(state="disabled")
        progress.start(12)
        status_var.set("Extrayendo texturas…" if v_mode.get() == "tex" else "Convirtiendo proyecto…")
        status_dot.configure(fg=C["warning"])
        write("")
        write(("Extrayendo texturas: " if v_mode.get() == "tex" else "Iniciando conversión: ")
              + os.path.basename(path), "info")

        kwargs = dict(
            cameras=v_cams.get(),
            animations=v_anim.get(),
            textures=v_tex.get(),
            save_textures=v_savetex.get(),
            textures_only=v_mode.get() == "tex",
            fmt=v_fmt.get(),
            blender=v_blender.get().strip().strip('"') or None
        )
        args = (path, output, v_lights.get(), v_ref.get(),
                float(v_crease.get()), v_flat.get())
        threading.Thread(target=work, daemon=True, args=(args, kwargs)).start()

    go_btn.configure(command=go)

    def poll():
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "log":
                    write(payload)
                else:
                    progress.stop()
                    state["running"] = False
                    go_btn.configure(state="normal")
                    if kind == "done":
                        outputs = payload
                        state["out"] = outputs[0] if outputs else None
                        open_btn.configure(state="normal" if state["out"] else "disabled")
                        status_var.set("Proceso completado")
                        status_dot.configure(fg=C["success"])
                        for output_path in outputs:
                            write("OK  →  " + output_path, "success")
                        messagebox.showinfo("Conversión terminada",
                                            "Se generó correctamente:\n\n" + "\n".join(outputs))
                    else:
                        status_var.set("La operación terminó con errores")
                        status_dot.configure(fg=C["error"])
                        write("ERROR  →  " + payload, "error")
                        messagebox.showerror("No se pudo completar", payload)
        except queue.Empty:
            pass
        root.after(100, poll)

    if initial:
        v_out.set(os.path.splitext(initial)[0] + default_ext())
    set_mode()
    refresh_hint()
    poll()
    root.mainloop()



def main():
    argv = sys.argv[1:]
    # Sin argumentos (doble clic) o --gui: interfaz gráfica
    if not argv or argv == ['--gui']:
        try:
            run_gui(); return
        except ImportError:
            print('tkinter no está disponible; usando modo consola.')
        except Exception:
            _report_crash(*sys.exc_info()); return
        path = input('Arrastra aquí el archivo .zip/.proj y pulsa Enter: ').strip().strip('"')
        if path: convert_all(path, os.path.splitext(path)[0] + '.glb')
        _pause(); return
    pause = _own_console()
    try:
        ap = argparse.ArgumentParser(description='Convierte proyectos Prisma 3D (.proj o .zip) a .glb')
        ap.add_argument('input'); ap.add_argument('-o', '--output')
        ap.add_argument('--lights', action='store_true', help='exportar luces (KHR_lights_punctual)')
        ap.add_argument('--cameras', action='store_true', help='exportar cámaras')
        ap.add_argument('--no-animations', action='store_true', help='no exportar animaciones')
        ap.add_argument('--no-textures', action='store_true', help='no incrustar texturas en el GLB')
        ap.add_argument('--save-textures', action='store_true', help='guardar además las texturas como imágenes (carpeta <salida>_texturas)')
        ap.add_argument('--format', choices=['glb', 'gltf', 'blend'], help='formato de salida: glb (un archivo), gltf (.gltf + .bin + carpeta de texturas) o blend (necesita Blender)')
        ap.add_argument('--blender', help='ruta de blender.exe (si no se indica, se busca automáticamente)')
        ap.add_argument('--textures-only', action='store_true', help='solo extraer las texturas, sin generar el GLB')
        ap.add_argument('--include-reference', action='store_true', help='incluir los planos de imagen de referencia ("Preference")')
        ap.add_argument('--crease', type=float, default=60.0, help='ángulo de suavizado de normales (grados, def. 60)')
        ap.add_argument('--flat', action='store_true', help='sombreado plano (normales por cara)')
        ap.add_argument('--gui', action='store_true', help='abrir la interfaz gráfica con el archivo ya cargado')
        a = ap.parse_args(argv)
        if a.gui:
            run_gui(a.input); return
        ext_out = os.path.splitext(a.output or '')[1].lower()
        fmt = a.format or ('gltf' if ext_out == '.gltf' else 'blend' if ext_out == '.blend' else 'glb')
        out = a.output or os.path.splitext(a.input)[0] + {'gltf': '.gltf', 'blend': '.blend'}.get(fmt, '.glb')
        convert_all(a.input, out, a.lights, a.include_reference, a.crease, a.flat, cameras=a.cameras,
                    animations=not a.no_animations, textures=not a.no_textures,
                    save_textures=a.save_textures, textures_only=a.textures_only, fmt=fmt, blender=a.blender)
    except SystemExit as e:
        if e.code not in (None, 0): print(e)
        if pause: _pause()
        raise
    except Exception:
        import traceback; traceback.print_exc()
        if pause: _pause()
        sys.exit(1)
    if pause: _pause()

if __name__ == '__main__':
    _install_crash_handler()
    main()
