#!/usr/bin/env python3
"""
NeuroVision: cinematic 3D brain with cortex folds, arteries, veins and neural signals.

    pip install numpy scipy
    python neuro_brain.py                      # builds brain.html and opens it
    python neuro_brain.py --quality high       # finer surface (needs a good GPU)
    python neuro_brain.py --mesh pial.obj      # use a real MRI-derived surface instead
    python neuro_brain.py --video out.mp4      # export video (needs playwright + ffmpeg)

The anatomy is procedurally modelled for visual effect. It is NOT a medical atlas.
"""
import argparse, base64, json, os, shutil, struct, subprocess, webbrowser
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

rng = np.random.default_rng(11)

# ------------------------------------------------------------------ noise
_LAT = np.random.default_rng(3).random((64, 64, 64)).astype(np.float32) * 2 - 1

def noise(p):
    i = np.floor(p).astype(np.int64); f = p - i; f = f*f*f*(f*(f*6-15)+10)
    i0 = i & 63; i1 = (i + 1) & 63
    x0, y0, z0 = i0.T; x1, y1, z1 = i1.T; fx, fy, fz = f.T
    def L(a, b, t): return a + (b - a) * t
    return L(L(L(_LAT[x0,y0,z0], _LAT[x1,y0,z0], fx), L(_LAT[x0,y1,z0], _LAT[x1,y1,z0], fx), fy),
             L(L(_LAT[x0,y0,z1], _LAT[x1,y0,z1], fx), L(_LAT[x0,y1,z1], _LAT[x1,y1,z1], fx), fy), fz)

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# ------------------------------------------------------------------ anatomy
# Axes: +x = subject's right, +y = up, +z = front (anterior)
def cortex(d, side):
    """Map unit directions to the surface of one hemisphere. Returns (points, sulcus depth 0..1)."""
    d = unit(d); x, y, z = d.T
    out = x * side
    r = np.ones(len(d))
    low = np.clip(-y, 0, 1)
    temporal = np.exp(-(((y+.55)/.28)**2 + ((z-.22)/.42)**2)) * np.clip(out, 0, 1)
    r += .20 * temporal                                   # temporal lobe
    notch = np.exp(-(((y+.22-.35*(.3-z))/.075)**2)) * np.clip(out*1.6, 0, 1) * np.clip(1-((z-.15)/.65)**2, 0, 1)
    r -= .12 * notch                                      # lateral (Sylvian) fissure
    cz = .05 - .28*np.clip(y, 0, 1)
    central = np.exp(-(((z-cz-.04*np.sin(y*14))/.028)**2)) * np.clip((y+.05)*3, 0, 1) * np.clip(out*3, 0, 1)

    q = d * np.array([3.9, 3.9, 3.3]) + side * 7.0
    w = np.stack([noise(q*.9+11.3), noise(q*.9+27.1), noise(q*.9+43.7)], 1)
    n1 = noise(q + .75*w)
    s1 = np.exp(-np.abs(n1/.13)**1.5)                            # primary winding sulci
    q2 = d * 7.5 + side * 3.0
    n2 = noise(q2 + .8*np.stack([noise(q2+5.), noise(q2+9.), noise(q2+13.)], 1))
    s2 = np.exp(-(n2/.09)**2)                             # secondary sulci
    depth = np.clip(np.maximum.reduce([s1, .3*s2, central, notch]), 0, 1)
    r += .05*np.clip(np.abs(n1)*2.6, 0, 1)**.5 + .002*noise(d*22.)
    r *= 1 - .095*s1 - .016*s2 - .06*central

    p = d * r[:, None] * np.array([.74, .80, 1.22])
    p[:, 0] = side * np.where(out > 0, p[:, 0]*side, p[:, 0]*side*.10) + side*.035   # flat medial wall
    p[:, 1] = np.where(p[:, 1] < -.22, -.22 + (p[:, 1]+.22)*(.55 + .45*np.clip(temporal*2, 0, 1)), p[:, 1])
    p[:, 1] += .05*np.clip(p[:, 2], 0, 1) * low[:]
    return p, depth

def cerebellum(d):
    d = unit(d); x, y, z = d.T
    folia = np.abs(np.sin((y + .25*z*z + .05*noise(d*5.))*46))
    depth = (1-folia)**3
    r = 1 - .035*depth - .10*np.exp(-(x/.09)**2)*np.clip(-z, 0, 1)
    p = d * r[:, None] * np.array([.68, .34, .46]) + np.array([0, -.54, -.64])
    return p, depth

def icosphere(level):
    t = (1 + 5**.5) / 2
    v = unit(np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],
                       [t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]], float))
    f = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
                  [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
    for _ in range(level):
        e = np.sort(np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        m = inv.reshape(3, -1) + len(v)
        v = np.concatenate([v, unit(v[ue[:,0]] + v[ue[:,1]])])
        a, b, c = f.T; ab, bc, ca = m
        f = np.concatenate([np.stack(s, 1) for s in ((a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca))])
    return v, f

def normals(p, f):
    fn = np.cross(p[f[:,1]]-p[f[:,0]], p[f[:,2]]-p[f[:,0]])
    n = np.zeros_like(p)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(f[:, k], fn[:, a], len(p))
    return unit(n)

def build_surface(level):
    v, f = icosphere(level)
    parts = []
    for p, depth in (cortex(v, 1), cortex(v, -1), cerebellum(icosphere(level-1)[0])):
        faces = f if len(p) == len(v) else icosphere(level-1)[1]
        n = normals(p, faces)
        if np.mean(np.sum(n*(p-p.mean(0)), 1)) < 0:
            faces = faces[:, ::-1]; n = -n
        parts.append((p, n, depth, faces))
    stem = smooth_path([(0,-.22,-.08),(0,-.48,-.14),(0,-.68,-.17),(0,-.92,-.27),(0,-1.18,-.38)])
    u = np.linspace(0, 1, len(stem))
    rad = np.interp(u, [0, .22, .42, .62, 1], [.17, .17, .21, .12, .085])      # midbrain, pons, medulla
    p, n, arc, faces = tubes([(stem, rad)], 96)
    parts.append((p, n, .18*np.abs(np.sin(np.arctan2(p[:,0], p[:,2]+.2)*9))**6, faces))
    return merge(parts)

def merge(parts):
    off, P, N, A, F = 0, [], [], [], []
    for p, n, a, f in parts:
        P.append(p); N.append(n); A.append(a); F.append(f + off); off += len(p)
    return [np.concatenate(x) for x in (P, N, A, F)]

# ------------------------------------------------------------------ external mesh
def load_mesh(path):
    """OBJ, binary STL, or FreeSurfer surface (lh.pial / rh.pial)."""
    raw = Path(path).read_bytes()
    if path.lower().endswith(".obj"):
        v, f = [], []
        for line in raw.decode(errors="ignore").splitlines():
            s = line.split()
            if not s: continue
            if s[0] == "v": v.append([float(x) for x in s[1:4]])
            elif s[0] == "f":
                ix = [int(t.split("/")[0]) for t in s[1:]]
                ix = [i-1 if i > 0 else len(v)+i for i in ix]
                f += [[ix[0], ix[k], ix[k+1]] for k in range(1, len(ix)-1)]
        v, f = np.array(v, float), np.array(f)
    elif raw[:3] == b"\xff\xff\xfe":
        i = raw.index(b"\n\n", 3) + 2
        nv, nf = struct.unpack(">ii", raw[i:i+8]); i += 8
        v = np.frombuffer(raw, ">f4", nv*3, i).reshape(-1, 3).astype(float)
        f = np.frombuffer(raw, ">i4", nf*3, i+nv*12).reshape(-1, 3).astype(int)
    else:
        nf = struct.unpack("<I", raw[80:84])[0]
        rec = np.frombuffer(raw, np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]), nf, 84)
        v, inv = np.unique(rec["v"].reshape(-1, 3), axis=0, return_inverse=True)
        v, f = v.astype(float), inv.reshape(-1, 3)
    # medical files are usually RAS (z up): convert to y up, then fit to the scene
    if not path.lower().endswith(".obj"):
        v = v[:, [0, 2, 1]]; f = f[:, ::-1]
    v -= (v.max(0)+v.min(0))/2
    v *= 2.4 / np.ptp(v, axis=0).max()
    n = normals(v, f)
    # cavity estimate: vertices below their neighbours' mean are inside sulci
    acc, cnt = np.zeros_like(v), np.zeros(len(v))
    for a, b in ((0,1),(1,2),(2,0)):
        for i, j in ((a,b),(b,a)):
            np.add.at(acc, f[:,i], v[f[:,j]]); np.add.at(cnt, f[:,i], 1)
    cav = np.sum((acc/np.maximum(cnt,1)[:,None]-v)*n, 1)
    depth = np.clip(cav/(np.percentile(np.abs(cav), 95)+1e-9), 0, 1)
    return [v, n, depth, f]

# ------------------------------------------------------------------ vessels
def smooth_path(ctrl, step=.012):
    c = np.array(ctrl, float)
    c = np.vstack([2*c[0]-c[1], c, 2*c[-1]-c[-2]])
    out = []
    for i in range(1, len(c)-2):
        p0, p1, p2, p3 = c[i-1:i+3]
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(p2-p1)/step)), endpoint=False)[:, None]
        out.append(.5*(2*p1+(p2-p0)*t+(2*p0-5*p1+4*p2-p3)*t*t+(3*p1-p0-3*p2+p3)*t**3))
    out.append(c[-2:-1])
    return np.vstack(out)

def grow(d, heading, r, length, side, lift, out, gen=0):
    """Meandering branching tree that walks over the hemisphere surface."""
    d = unit(d); h = unit(heading - d*np.dot(heading, d))
    dirs, step = [d], .025
    for k in range(int(length/step)):
        h = unit(h + .22*rng.normal(size=3))
        h = unit(h - d*np.dot(h, d))
        d = unit(d + h*step)
        if d[0]*side < .03:                       # stay on this hemisphere
            d[0] = .03*side; d = unit(d); h[0] = -h[0]
        dirs.append(d)
        if gen < 3 and k > 3 and rng.random() < .11:
            turn = unit(np.cross(d, h))*rng.choice([-1, 1])
            grow(d, unit(h*.55+turn), r*.62, length*(1-k*step/length)*.7+.06, side, lift, out, gen+1)
    if len(dirs) < 3: return
    pts, depth = cortex(np.array(dirs), side)
    pts += unit(np.array(dirs)) * (lift + r + .026*depth)[:, None]   # bridge over sulci
    for _ in range(5): pts[1:-1] = (pts[:-2] + 2*pts[1:-1] + pts[2:])/4
    out.append((pts, np.linspace(r, max(r*.28, .0016), len(pts))))

def vessels():
    art, vein = [], []
    def trunk(ctrl, r0, r1, bag):
        p = smooth_path(ctrl); bag.append((p, np.linspace(r0, r1, len(p))))
    # basilar artery and brainstem supply
    trunk([(0,-1.20,-.34),(0,-.95,-.20),(0,-.70,-.05),(0,-.52,.04)], .030, .025, art)
    for s in (-1, 1):
        trunk([(.17*s,-1.25,.12),(.15*s,-.85,.20),(.14*s,-.55,.24),(.16*s,-.42,.20)], .032, .026, art)   # internal carotid
        trunk([(0,-.52,.04),(.13*s,-.47,.08),(.16*s,-.42,.20),(.06*s,-.40,.40),(0,-.38,.44)], .019, .015, art)  # circle of Willis
        def on(d, lift=.03):
            p, _ = cortex(np.array([d], float), s); return p[0] + unit(np.array(d, float))*lift
        trunk([(.16*s,-.42,.20),(.36*s,-.40,.28), on((s*.9,-.40,.30)), on((s,-.22,.12))], .024, .017, art)   # middle cerebral
        for tgt in [(.6,.9,.3),(.8,.6,.75),(.9,.55,-.1),(.8,.4,-.7),(.8,-.15,-.75),(.7,.1,.95),(.9,-.6,-.2),(.65,-.55,.7)]:
            a, b = unit(np.array([1,-.22,.12])), unit(np.array(tgt, float))
            a[0] *= s; b[0] *= s
            grow(a, b-a, .0125, 1.25, s, .004, art)
        for start, to in [((.1,-.35,1),(0,1,.1)), ((.1,.5,1),(0,.6,-1)), ((.1,1,.2),(.5,0,-1)),      # anterior cerebral
                          ((.2,-.6,-.8),(.5,.4,-1)), ((.4,-.5,-.6),(1,0,-.6))]:                        # posterior cerebral
            a = unit(np.array(start, float)); b = unit(np.array(to, float)); a[0] *= s; b[0] *= s
            grow(a, b, .011, 1.1, s, .004, art)
        # superficial veins climbing into the superior sagittal sinus
        for z in np.linspace(-.8, .8, 7):
            a = unit(np.array([.09*s, .9, z + rng.normal()*.05]))
            grow(a, np.array([s, -.55, rng.normal()*.45]), .0145, rng.uniform(.6, 1.1), s, .016, vein)
    zs = np.linspace(1.25, -2.0, 60)
    mid = np.stack([np.zeros_like(zs), np.sin(zs), np.cos(zs)], 1)
    top = cortex(unit(mid + np.array([.02,0,0])), 1)[0]; top[:, 0] = 0; top += mid*.028
    vein.append((smooth_path(top[::3]), np.linspace(.012, .036, len(smooth_path(top[::3])))))           # sagittal sinus
    for s in (-1, 1):
        trunk([tuple(top[-1]), (.30*s,-.34,-1.12), (.55*s,-.42,-.80), (.42*s,-.66,-.45), (.30*s,-.92,-.30)], .035, .028, vein)
    return art, vein

def tubes(paths, sides):
    P, N, A, F, off = [], [], [], [], 0
    ang = np.linspace(0, 2*np.pi, sides, endpoint=False)
    for pts, rad in paths:
        t = unit(np.gradient(pts, axis=0))
        ref = np.array([1., 0, 0]) if abs(t[0][0]) < .9 else np.array([0, 1., 0])
        nrm = []
        for ti in t:                                  # parallel transport frame
            ref = unit(ref - ti*np.dot(ref, ti)); nrm.append(ref)
        nrm = np.array(nrm); bi = np.cross(t, nrm)
        ring = nrm[:,None,:]*np.cos(ang)[None,:,None] + bi[:,None,:]*np.sin(ang)[None,:,None]
        P.append((pts[:,None,:] + ring*rad[:,None,None]).reshape(-1,3)); N.append(ring.reshape(-1,3))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        A.append(np.repeat(s, sides))
        i = np.arange(len(pts)-1)[:,None]*sides + np.arange(sides)[None,:]
        j = np.arange(len(pts)-1)[:,None]*sides + (np.arange(sides)+1)[None,:] % sides
        F.append(np.stack([i, j, i+sides, j, j+sides, i+sides], -1).reshape(-1,3) + off)
        off += len(pts)*sides
    return [np.concatenate(x) for x in (P, N, A, F)]

# ------------------------------------------------------------------ neural network
def network(surf, n_nodes):
    idx = rng.choice(len(surf), n_nodes, replace=False)
    nodes = surf[idx] * rng.uniform(.55, .97, n_nodes)[:, None]
    hubs = rng.choice(n_nodes, 22, replace=False)
    size = rng.uniform(2.5, 6, n_nodes); size[hubs] = rng.uniform(14, 24, len(hubs))
    tree = cKDTree(nodes); edges = set()
    for i, nb in enumerate(tree.query(nodes, 5)[1]):
        for j in nb[1:]:
            if rng.random() < .6: edges.add((i, int(j)))
        h = hubs[np.argsort(np.linalg.norm(nodes[hubs]-nodes[i], axis=1))[rng.integers(0, 3)]]
        if i != h: edges.add((i, int(h)))
    t = np.linspace(0, 1, 15)[:, None]
    verts = []
    for i, j in edges:
        a, b = nodes[i], nodes[j]
        c = (a+b)/2*rng.uniform(.82, 1.08) + rng.normal(size=3)*.03     # bowed fibre
        curve = (1-t)**2*a + 2*(1-t)*t*c + t*t*b
        data = np.c_[curve, t[:,0], np.full(15, rng.random())]
        verts.append(np.repeat(data, 2, axis=0)[1:-1])
    return np.concatenate(verts), np.c_[nodes, size, rng.random(n_nodes)]

# ------------------------------------------------------------------ export
def b64(a, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(a, dtype)).decode()

def build(args):
    if args.mesh:
        surface = load_mesh(args.mesh)
    else:
        surface = build_surface({"low": 6, "medium": 7, "high": 8}[args.quality])
    P, N, A, F = surface
    art, vein = (([], []) if args.mesh else vessels())
    data = {"surf": {"v": b64(np.c_[P, N, A]), "i": b64(F, "<u4")}}
    for name, paths in (("art", art), ("vein", vein)):
        if paths:
            p, n, a, f = tubes(paths, 9)
            data[name] = {"v": b64(np.c_[p, n, a]), "i": b64(f, "<u4")}
    lines, nodes = network(P, args.nodes)
    data["lines"], data["nodes"] = b64(lines), b64(nodes)
    tpl = VIEWER
    out = Path(args.out).resolve()
    out.write_text(tpl.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    print(f"Built {out}  ({out.stat().st_size/1e6:.1f} MB, {len(F):,} surface triangles, "
          f"{len(art)} arteries, {len(vein)} veins)")
    return out

def export_video(html, args):
    from playwright.sync_api import sync_playwright
    if not shutil.which("ffmpeg"): raise SystemExit("ffmpeg not found on PATH")
    w, h = map(int, args.size.split("x"))
    ff = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","image2pipe","-framerate",str(args.fps),"-i","-",
                           "-c:v","libx264","-crf","17","-pix_fmt","yuv420p",args.video], stdin=subprocess.PIPE)
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=["--use-angle=default","--ignore-gpu-blocklist","--enable-unsafe-swiftshader"])
        pg = br.new_page(viewport={"width": w, "height": h})
        pg.goto(html.as_uri() + "?capture=1"); pg.wait_for_function("window.ready===true", timeout=180000)
        total = int(args.seconds*args.fps)
        for k in range(total):
            pg.evaluate(f"renderAt({k/total*24})")          # one full 24 s camera tour
            ff.stdin.write(pg.screenshot(type="jpeg", quality=95, timeout=180000))
            if k % args.fps == 0: print(f"frame {k}/{total}", flush=True)
        br.close()
    ff.stdin.close(); ff.wait()
    print("Saved", args.video)

# ------------------------------------------------------------------ WebGL2 renderer
VIEWER = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroVision</title><style>
html,body{margin:0;height:100%;background:#02040a;overflow:hidden;font:13px system-ui,sans-serif;color:#cfe0ff}
canvas{width:100%;height:100%;display:block;touch-action:none}
#ui{position:fixed;left:0;right:0;bottom:14px;display:flex;gap:8px;justify-content:center;flex-wrap:wrap}
button{background:#0c1630cc;color:inherit;border:1px solid #2b4478;border-radius:20px;padding:8px 14px;cursor:pointer}
button.on{background:#2453b8}
</style></head><body><canvas id="c"></canvas>
<div id="ui"><button data-m="0">Anatomy</button><button data-m="1">Hologram</button><button data-m="2">Vessels</button>
<button id="tour">Cinematic tour</button><button id="rec">Record</button></div>
<script>
const DATA=/*DATA*/null, CAPTURE=location.search.includes('capture');
const cv=document.getElementById('c'), gl=cv.getContext('webgl2',{antialias:false,preserveDrawingBuffer:true});
if(!gl){document.body.textContent='WebGL2 is not available in this browser.';throw 0}
const HDR=!!gl.getExtension('EXT_color_buffer_float');
function prog(vs,fs){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
 const o=gl.createShader(t);gl.shaderSource(o,'#version 300 es\nprecision highp float;\n'+s);gl.compileShader(o);
 if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);gl.attachShader(p,o)}
 gl.linkProgram(p);const u={};return{p,u:n=>u[n]??(u[n]=gl.getUniformLocation(p,n))}}
const dec=(s,T)=>new T(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
function vao(v,layout,idx){const a=gl.createVertexArray();gl.bindVertexArray(a);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,v,gl.STATIC_DRAW);
 const stride=layout.reduce((x,y)=>x+y,0)*4;let off=0;
 layout.forEach((n,i)=>{gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,n,gl.FLOAT,false,stride,off);off+=n*4});
 let count=v.length*4/stride;
 if(idx){gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);count=idx.length}
 gl.bindVertexArray(null);return{a,count}}
const mesh=d=>d&&vao(dec(d.v,Float32Array),[3,3,1],dec(d.i,Uint32Array));
const surf=mesh(DATA.surf),art=mesh(DATA.art),vein=mesh(DATA.vein);
const lines=vao(dec(DATA.lines,Float32Array),[3,1,1]),nodes=vao(dec(DATA.nodes,Float32Array),[3,1,1]);

const NOISE=`
float h(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float n(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
 return mix(mix(mix(h(i),h(i+vec3(1,0,0)),f.x),mix(h(i+vec3(0,1,0)),h(i+vec3(1,1,0)),f.x),f.y),
 mix(mix(h(i+vec3(0,0,1)),h(i+vec3(1,0,1)),f.x),mix(h(i+vec3(0,1,1)),h(i+vec3(1,1,1)),f.x),f.y),f.z);}`;
const MVS=`layout(location=0)in vec3 P;layout(location=1)in vec3 N;layout(location=2)in float A;
uniform mat4 M;out vec3 p,nn;out float a;void main(){p=P;nn=N;a=A;gl_Position=M*vec4(P,1);}`;
const LIGHT=`
uniform vec3 eye;
vec3 lit(vec3 base,vec3 N,vec3 V,float gloss,float ao){
 vec3 c=base*(vec3(.10,.09,.12)*ao);
 vec3 L[3]=vec3[3](normalize(V+vec3(.5,.8,.2)),normalize(vec3(-.9,.2,.3)),normalize(vec3(.3,.1,-1.)));
 vec3 C[3]=vec3[3](vec3(.95,.86,.78),vec3(.22,.32,.55),vec3(.35,.45,.9));
 for(int i=0;i<3;i++){float w=clamp((dot(N,L[i])+.35)/1.35,0.,1.);
  vec3 scatter=vec3(.25,.04,.02)*(1.-w)*w;            // soft tissue light bleed
  float s=pow(max(dot(N,normalize(L[i]+V)),0.),gloss)*gloss*.006;
  c+=(base*w*w+scatter*base)*C[i]*ao+C[i]*s*ao;}
 return c+vec3(.12,.2,.45)*pow(1.-max(dot(N,V),0.),3.)*.8;}`;

const tissue=prog(MVS,`in vec3 p,nn;in float a;out vec4 o;`+NOISE+LIGHT+`
void main(){vec3 V=normalize(eye-p),N=normalize(nn);
 // fine relief
 float e=.006;vec3 q=p*48.;float b=n(q);
 vec3 g=vec3(n(q+vec3(e*48.,0,0))-b,n(q+vec3(0,e*48.,0))-b,n(q+vec3(0,0,e*48.))-b);
 N=normalize(N-.2*(g-N*dot(g,N)));
 // two scales of branching surface microvessels
 vec3 w=vec3(n(p*9.),n(p*9.+7.),n(p*9.+19.));
 float c1=1.-smoothstep(0.,.045,abs(n(p*13.+w*2.2)-.5));
 float c2=1.-smoothstep(0.,.06,abs(n(p*34.+w*3.)-.5));
 vec3 base=mix(vec3(.46,.20,.19),vec3(.60,.34,.30),n(p*6.));
 base=mix(base,vec3(.26,.055,.06),smoothstep(.15,1.,a)*.8);
 base=mix(base,vec3(.36,.015,.02),c1*.75*smoothstep(.3,.65,n(p*4.+3.)));
 base=mix(base,vec3(.42,.04,.05),c2*.45);
 o=vec4(lit(base,N,V,90.,1.-.6*a),1);}`);

const tube=prog(MVS,`in vec3 p,nn;in float a;out vec4 o;uniform vec3 col;uniform float t,dir,glow;`+NOISE+LIGHT+`
void main(){vec3 V=normalize(eye-p),N=normalize(nn);
 vec3 c=lit(col*(.85+.3*n(p*60.)),N,V,70.,1.);
 float pulse=pow(.5+.5*sin(a*14.-t*4.*dir),14.);
 c+=col*(pulse*(1.2+glow*2.)+glow*.55);o=vec4(c,1);}`);

const shell=prog(MVS,`in vec3 p,nn;in float a;out vec4 o;uniform vec3 eye;uniform float k;
void main(){float f=pow(1.-abs(dot(normalize(nn),normalize(eye-p))),2.6);
 o=vec4(vec3(.05,.17,.55)*(f*.4+a*.03+.002)*k,1);}`);

const fibre=prog(`layout(location=0)in vec3 P;layout(location=1)in float S;layout(location=2)in float R;
uniform mat4 M;uniform float t;out float s,r;void main(){s=S;r=R;gl_Position=M*vec4(P,1);}`,
`in float s,r;out vec4 o;uniform float t,k;
void main(){float head=fract(t*(.12+r*.2)+r*7.),d=head-s;
 float pulse=step(.6,r)*exp(-d*d*500.);
 o=vec4((vec3(.10,.19,.36)*.55+vec3(.7,.9,1.)*pulse*1.6)*k,1);}`);

const dots=prog(`layout(location=0)in vec3 P;layout(location=1)in float S;layout(location=2)in float R;
uniform mat4 M;uniform float t,px;out float tw,big;
void main(){gl_Position=M*vec4(P,1);tw=.7+.3*sin(t*(1.+R*3.)+R*40.);big=step(12.,S);
 gl_PointSize=clamp(S*px/gl_Position.w,1.5,120.);}`,
`in float tw,big;out vec4 o;uniform float k;
void main(){vec2 q=gl_PointCoord*2.-1.;float d=dot(q,q);if(d>1.)discard;
 vec3 c=vec3(.85,.93,1.)*exp(-d*18.)*2.2+vec3(.2,.45,1.)*exp(-d*4.)*.35;
 o=vec4(c*tw*(1.+big*.6)*(1.-d)*k,1);}`);

const QUAD=`out vec2 uv;void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0,1);}`;
const blur=prog(QUAD,`in vec2 uv;out vec4 o;uniform sampler2D s;uniform vec2 d;uniform float th;
void main(){vec3 c=vec3(0);float w[5]=float[5](.227,.195,.122,.054,.016);
 for(int i=-4;i<=4;i++){vec3 x=texture(s,uv+d*float(i)).rgb;c+=max(x-th,0.)*w[abs(i)];}o=vec4(c,1);}`);
const comp=prog(QUAD,`in vec2 uv;out vec4 o;uniform sampler2D s,b1,b2,b3;uniform float t;
void main(){vec2 q=uv-.5;float ca=dot(q,q)*.004;
 vec3 c=vec3(texture(s,uv-q*ca).r,texture(s,uv).g,texture(s,uv+q*ca).b);
 c+=texture(b1,uv).rgb*.45+texture(b2,uv).rgb*.45+texture(b3,uv).rgb*.5;
 c+=vec3(.004,.008,.022)*(1.-length(q));
 c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
 c=pow(c,vec3(1./2.2))*(1.-.55*dot(q,q));
 c+=(fract(sin(dot(uv*(t+1.),vec2(12.9,78.2)))*43758.5)-.5)/180.;o=vec4(c,1);}`);

function target(w,h,depth,samples){const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);let tex=null;
 const fmt=HDR?gl.RGBA16F:gl.RGBA8;
 if(samples){const r=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,r);
  gl.renderbufferStorageMultisample(gl.RENDERBUFFER,samples,fmt,w,h);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.RENDERBUFFER,r)}
 else{tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);gl.texStorage2D(gl.TEXTURE_2D,1,fmt,w,h);
  for(const[k,v]of[['MIN_FILTER',gl.LINEAR],['MAG_FILTER',gl.LINEAR],['WRAP_S',gl.CLAMP_TO_EDGE],['WRAP_T',gl.CLAMP_TO_EDGE]])
   gl.texParameteri(gl.TEXTURE_2D,gl['TEXTURE_'+k],v);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0)}
 if(depth){const d=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,d);
  gl.renderbufferStorageMultisample(gl.RENDERBUFFER,samples,gl.DEPTH_COMPONENT24,w,h);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,d)}
 return{f,tex,w,h}}
let W=0,H=0,ms,scene,bl=[];
function resize(){const dpr=CAPTURE?1:Math.min(devicePixelRatio,2),w=cv.clientWidth*dpr|0,hh=cv.clientHeight*dpr|0;
 if(w===W&&hh===H)return;W=cv.width=w;H=cv.height=hh;
 ms=target(W,H,true,Math.min(4,gl.getParameter(gl.MAX_SAMPLES)));scene=target(W,H);
 bl=[2,4,8].map(d=>[target(W/d|0,H/d|0),target(W/d|0,H/d|0)])}

const sub=(a,b)=>a.map((v,i)=>v-b[i]),norm=a=>{const l=Math.hypot(...a);return a.map(v=>v/l)},
 cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function camera(eye,at,asp){const z=norm(sub(eye,at)),x=norm(cross([0,1,0],z)),y=cross(z,x);
 const f=1/Math.tan(.31),fx=asp<1?f:f/asp,fy=asp<1?f*asp:f,n=.03,F=50,A=(F+n)/(n-F),B=2*F*n/(n-F),out=[];
 const V=[x,y,z].map(a=>[...a,-dot(a,eye)]);
 for(let c=0;c<4;c++)out.push(fx*V[0][c],fy*V[1][c],A*V[2][c]+(c===3?B:0),-V[2][c]);
 return{M:new Float32Array(out),fy}}

let mode=1,yaw=-1.2,pitch=.22,dist=5,tour=true,clock=0;
const ease=x=>x<0?0:x>1?1:x*x*(3-2*x);
function tourAt(t){t%=24;
 // 0-7s anatomy orbit, 7-13 hologram, 13-18 dive into the network, 18-21 vessels, 21-24 pull back
 mode=t<7?0:t<18?1:t<22?2:0;
 yaw=-1.45+t/24*Math.PI*2;pitch=.2+.25*Math.sin(t/24*Math.PI*2);
 dist=5-3.6*ease((t-12.5)/3)+3.6*ease((t-17)/2);}

function draw(t){resize();if(CAPTURE||tour)tourAt(t);
 const eye=[dist*Math.cos(pitch)*Math.sin(yaw),dist*Math.sin(pitch)-.1,dist*Math.cos(pitch)*Math.cos(yaw)];
 const{M,fy}=camera(eye,[0,-.12,0],W/H);
 const use=p=>{gl.useProgram(p.p);gl.uniformMatrix4fv(p.u('M'),false,M);gl.uniform3fv(p.u('eye'),eye);
  gl.uniform1f(p.u('t'),t);return p};
 const el=m=>{gl.bindVertexArray(m.a);gl.drawElements(gl.TRIANGLES,m.count,gl.UNSIGNED_INT,0)};
 gl.bindFramebuffer(gl.FRAMEBUFFER,ms.f);gl.viewport(0,0,W,H);gl.clearColor(.0006,.0012,.004,1);
 gl.depthMask(true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);
 if(mode===0){use(tissue);el(surf)}
 use(tube);const g=mode===0?0:mode===1?.12:.3,dim=mode===1?.3:1;
 gl.uniform1f(tube.u('glow'),mode===1?0:g);
 for(const[m,c,d]of[[art,[.55,.018,.012],1],[vein,[.035,.075,.34],-.5]]){
  if(!m)continue;gl.uniform3f(tube.u('col'),c[0]*dim,c[1]*dim,c[2]*dim);gl.uniform1f(tube.u('dir'),d);el(m)}
 if(mode){gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.depthMask(false);
  use(shell);gl.uniform1f(shell.u('k'),mode===1?1:.45);el(surf);
  const near=Math.min(1,.45+dist/9);
  use(fibre);gl.uniform1f(fibre.u('k'),(mode===1?1:.25)*near);gl.bindVertexArray(lines.a);gl.drawArrays(gl.LINES,0,lines.count);
  use(dots);gl.uniform1f(dots.u('px'),fy*H/560);gl.uniform1f(dots.u('k'),mode===1?near:.18);
  gl.bindVertexArray(nodes.a);gl.drawArrays(gl.POINTS,0,nodes.count);}
 gl.bindFramebuffer(gl.READ_FRAMEBUFFER,ms.f);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,scene.f);
 gl.blitFramebuffer(0,0,W,H,0,0,W,H,gl.COLOR_BUFFER_BIT,gl.NEAREST);
 gl.disable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.bindVertexArray(null);
 const pass=(src,dst,dx,dy,th)=>{gl.bindFramebuffer(gl.FRAMEBUFFER,dst.f);gl.viewport(0,0,dst.w,dst.h);
  gl.useProgram(blur.p);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,src.tex);
  gl.uniform2f(blur.u('d'),dx,dy);gl.uniform1f(blur.u('th'),th);gl.drawArrays(gl.TRIANGLES,0,3)};
 let src=scene;bl.forEach(([a,b],i)=>{pass(src,a,1.4/a.w,0,i?0:.55);pass(a,b,0,1.4/b.h,0);src=b});
 gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,W,H);gl.useProgram(comp.p);
 [scene,bl[0][1],bl[1][1],bl[2][1]].forEach((x,i)=>{gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,x.tex);
  gl.uniform1i(comp.u(['s','b1','b2','b3'][i]),i)});
 gl.uniform1f(comp.u('t'),t%10);gl.drawArrays(gl.TRIANGLES,0,3);gl.activeTexture(gl.TEXTURE0);
 document.querySelectorAll('[data-m]').forEach(b=>b.classList.toggle('on',+b.dataset.m===mode));
 document.getElementById('tour')?.classList.toggle('on',tour);}

// interaction
let drag=null;
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];tour=false;cv.setPointerCapture(e.pointerId)};
cv.onpointerup=()=>drag=null;
cv.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.006;
 pitch=Math.max(-1.45,Math.min(1.45,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY]};
cv.onwheel=e=>{e.preventDefault();tour=false;dist=Math.max(.8,Math.min(10,dist*Math.exp(e.deltaY*.001)))};
document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>{tour=false;mode=+b.dataset.m});
document.getElementById('tour').onclick=()=>{tour=!tour;clock=0};
document.getElementById('rec').onclick=e=>{const chunks=[],r=new MediaRecorder(cv.captureStream(60),{videoBitsPerSecond:25e6});
 tour=true;clock=0;e.target.textContent='Recording…';
 r.ondataavailable=x=>chunks.push(x.data);r.onstop=()=>{const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(chunks,{type:r.mimeType}));a.download='brain.'+(r.mimeType.includes('mp4')?'mp4':'webm');a.click();
  e.target.textContent='Record'};r.start();setTimeout(()=>r.stop(),24000)};

if(CAPTURE){document.getElementById('ui').remove();window.renderAt=t=>{draw(t);gl.finish()};window.ready=true}
else{let last=performance.now();(function loop(now){clock+=Math.max(0,now-last)/1000;last=now;draw(clock);requestAnimationFrame(loop)})(last)}
</script></body></html>
'''

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="brain.html")
    ap.add_argument("--quality", choices=["low","medium","high"], default="medium")
    ap.add_argument("--nodes", type=int, default=750)
    ap.add_argument("--mesh", help="OBJ / STL / FreeSurfer surface (vessels are skipped)")
    ap.add_argument("--video", help="export MP4 to this path")
    ap.add_argument("--size", default="1080x1920"); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    page = build(args)
    if args.video: export_video(page, args)
    elif not args.no_open: webbrowser.open(page.as_uri())
