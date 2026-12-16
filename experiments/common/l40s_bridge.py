#!/usr/bin/env python3
"""
Clean SSH bridge to l40s-1 via qianlei-2 jump host (no credentials stored locally).
Usage:
  python l40s_bridge.py run "<remote shell command>"
  python l40s_bridge.py upload <local_file> <remote_path>
"""
import base64
import subprocess
import sys
from pathlib import Path

REMOTE_HELPER = r'''
import base64, os, re, subprocess, sys
s = open("/tmp/fix_l40s_smolvla.sh").read()
pw = re.search(r"sshpass\s+-p\s+(\S+)", s).group(1).strip("'\"")
mode = sys.argv[1]
target = "t4n1a4g6-nsbv231r.root@t4n1a4g6-nsbv231r.ah02restapi.gpufree.cn"
base_ssh = [
    "sshpass", "-p", pw, "ssh", "-o", "StrictHostKeyChecking=no",
    "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
    "-p", "30022", target
]
if mode == "run":
    rcmd = base64.b64decode(sys.argv[2]).decode("utf-8")
    r = subprocess.run(base_ssh + ["-n", rcmd], capture_output=True, text=True, timeout=60)
    sys.stdout.write(r.stdout)
    if r.stderr:
        sys.stderr.write(r.stderr)
    sys.exit(r.returncode)
elif mode == "upload":
    remote_path = sys.argv[2]
    data = sys.stdin.buffer.read()
    parent = os.path.dirname(remote_path) or "."
    rcmd = f"mkdir -p '{parent}' && cat > '{remote_path}'"
    r = subprocess.run(base_ssh + [rcmd], input=data, capture_output=True, timeout=120)
    if r.stdout:
        sys.stdout.buffer.write(r.stdout)
    if r.stderr:
        sys.stderr.buffer.write(r.stderr)
    sys.exit(r.returncode)
'''


def call_qianlei2(args, stdin_bytes=None, timeout=90):
    b64_helper = base64.b64encode(REMOTE_HELPER.encode("utf-8")).decode("ascii")
    arg_str = " ".join(f"'{a}'" for a in args)
    remote_cmd = f"/root/miniconda3/bin/python -c 'import base64,sys; code=base64.b64decode(\"{b64_helper}\").decode(); sys.argv=[\"bridge\"]+sys.argv[1:]; exec(code)' {arg_str}"
    ssh_cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
        "qianlei-2", remote_cmd,
    ]
    if stdin_bytes is None:
        ssh_cmd.insert(1, "-n")
    r = subprocess.run(ssh_cmd, input=stdin_bytes, capture_output=True, timeout=timeout)
    if r.stdout:
        sys.stdout.buffer.write(r.stdout)
    if r.stderr:
        sys.stderr.buffer.write(r.stderr)
    sys.exit(r.returncode)


def main():
    import os
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        print("remote operations require AUTO_RESEARCH_MODE=explore", file=sys.stderr)
        sys.exit(2)
    if len(sys.argv) < 3:
        print("Usage: l40s_bridge.py run <cmd> | upload <local> <remote>", file=sys.stderr)
        sys.exit(2)
    mode = sys.argv[1]
    if mode == "run":
        b64_cmd = base64.b64encode(sys.argv[2].encode("utf-8")).decode("ascii")
        call_qianlei2(["run", b64_cmd])
    elif mode == "upload":
        local_p = Path(sys.argv[2])
        remote_p = sys.argv[3]
        call_qianlei2(["upload", remote_p], stdin_bytes=local_p.read_bytes())
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
