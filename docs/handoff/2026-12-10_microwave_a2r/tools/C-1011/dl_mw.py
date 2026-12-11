import json, os, subprocess, hashlib
R = "b94ea770666b6c0f82e09a78e9fcb375b223e3b1"
for e in json.load(open("tree.json")):
    if e["type"] != "file": continue
    p = e["path"]; os.makedirs(os.path.dirname(p), exist_ok=True)
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-m", "300", f"https://hf-mirror.com/datasets/ForgeCAD/simready-assets/resolve/{R}/{p}", "-o", p], check=True)
    d = open(p, "rb").read()
    if "lfs" in e: assert hashlib.sha256(d).hexdigest() == e["lfs"]["oid"], p
    else: assert hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == e["oid"], p
print("downloaded and verified")
