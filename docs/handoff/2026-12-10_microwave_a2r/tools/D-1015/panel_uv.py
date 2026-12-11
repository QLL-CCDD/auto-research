import re, sys, numpy as np
txt = open(sys.argv[1]).read().split('\n')
blk = '\n'.join(txt[43837:44493])
def arr(name):
    m = re.search(name + r' = \[(.*?)\]\s*(\(|\n)', blk, re.S); return m.group(1)
pts = np.array(re.findall(r'\(([^()]*)\)', arr(r'point3f\[\] points')) and [[float(v) for v in t.split(',')] for t in re.findall(r'\(([^()]*)\)', arr(r'point3f\[\] points'))])
st = np.array([[float(v) for v in t.split(',')] for t in re.findall(r'\(([^()]*)\)', arr(r'texCoord2f\[\] primvars:st'))])
idx = np.array([int(v) for v in re.search(r'faceVertexIndices = \[(.*?)\]', blk).group(1).split(',')])
print("points", len(pts), "st", len(st), "idx", len(idx), "bbox", pts.min(0), pts.max(0))
# UsdTransform2d: scale, then rotate (ccw, deg), then translate
th = np.radians(-90); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
uv = (st * 8.54701) @ R.T + np.array([-1.10684, -1.18632])
P = pts[idx]
tri = P.reshape(-1, 3, 3); n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); n /= np.linalg.norm(n,axis=1)[:,None]+1e-12
front = np.repeat(n[:,1] < -0.99, 3)
A = np.c_[P[front][:,0], P[front][:,2], np.ones(front.sum())]
coef, res, *_ = np.linalg.lstsq(A, uv[front], rcond=None)
print("front verts", front.sum(), "front y", np.unique(P[front][:,1].round(5)), "max fit err", np.abs(A@coef-uv[front]).max())
print("uv = [x z 1] @", coef.round(4).tolist())
M = coef[:2].T; t = coef[2]
def xz(px, py, W=1536):
    u, v = px / W, 1 - py / W
    return np.linalg.solve(M, np.array([u, v]) - t)
for name, (x0,y0,x1,y1) in dict(start=(779,1272,1142,1433), stop=(394,1272,757,1433), zero=(651,1093,886,1248), display=(397,118,1139,315), nine=(908,915,1143,1070)).items():
    a, b = xz(x0,y0), xz(x1,y1); c = xz((x0+x1)/2, (y0+y1)/2)
    print(f"{name:8s} centre x {c[0]*1000:.1f} z {c[1]*1000:.1f} mm  size {abs(b[0]-a[0])*1000:.1f} x {abs(b[1]-a[1])*1000:.1f} mm")
S = st[front]; X = P[front]
A2 = np.c_[X[:,0], X[:,2], np.ones(len(X))]
c2 = np.linalg.lstsq(A2, S, rcond=None)[0]
print("raw st = [x z 1] @", c2.round(5).tolist(), "err", np.abs(A2@c2-S).max(), "st range", S.min(0), S.max(0))
print("uv range", uv[front].min(0), uv[front].max(0))
for i in np.argsort(X[:,0]+X[:,2])[[0,1,-2,-1]]: print(X[i], S[i], uv[front][i])
from PIL import Image
img = np.array(Image.open(sys.argv[2]).convert('RGB')); W = img.shape[0]
c = np.array([.188,.1973])
xs = np.arange(0.149, 0.227, 0.0002); zs = np.arange(0.2558, 0.1388, -0.0002)
gx, gz = np.meshgrid(xs, zs); S = np.c_[gx.ravel(), gz.ravel(), np.ones(gx.size)] @ c2
def sample(f):
    q = f(S) % 1.0
    return img[((1-q[:,1])*(W-1)).astype(int), (q[:,0]*(W-1)).astype(int)].reshape(len(zs), len(xs), 3)
s, T = 8.54701, np.array([-1.10684,-1.18632])
conv = {"spec_srt_cw": lambda S: np.c_[(S*s)[:,1], -(S*s)[:,0]] + T,
        "srt_ccw": lambda S: np.c_[-(S*s)[:,1], (S*s)[:,0]] + T,
        "trs": lambda S: np.c_[(S*s+T)[:,1], -(S*s+T)[:,0]],
        "rst_t": lambda S: np.c_[S[:,1], -S[:,0]]*s + T*np.array([1,1])}
tiles = [sample(conv[k]) for k in ("spec_srt_cw","srt_ccw","trs")]
gap = np.full((len(zs), 12, 3), 255, np.uint8)
Image.fromarray(np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], 1)).save("panel_conv.png")
