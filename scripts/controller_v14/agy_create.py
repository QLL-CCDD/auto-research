"""Create one authorized Antigravity conversation in the current project."""

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re


from controller_paths import find_repo_root, runtime_root

HERE = Path(__file__).resolve().parent
REPO = find_repo_root(HERE)
INTENTS_DIR = runtime_root(HERE) / "agy_create_intents"
QUEUE = Path(os.environ.get("AUTO_RESEARCH_QUEUE_DIR") or (REPO.parent / "offline-queue"))
ENDPOINT = "/product.v1.ConversationService/CreateConversation"
ROLES = ("direction", "idea_manager", "review")
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
CONVERSATION = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z", re.I)


def payload(queue, role, title, prompt):
    models = json.loads((queue / "role_models.json").read_text(encoding="utf-8-sig"))
    model = models.get(role) if isinstance(models, dict) else None
    if role not in ROLES or not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise ValueError("the requested role lacks a valid explicit model in role_models.json")
    if not title.strip() or any(char in title for char in "\r\n\x00") or not prompt.strip():
        raise ValueError("a one-line title and nonempty UTF-8 prompt are required")
    return {"title": title, "model": model, "prompt": [{"text": prompt}]}


def environment(env):
    parent = env.get("ANTIGRAVITY_CONVERSATION_ID", "")
    project = env.get("ANTIGRAVITY_PROJECT_ID", "")
    token = env.get("ANTIGRAVITY_CSRF_TOKEN", "")
    address = env.get("ANTIGRAVITY_LS_ADDRESS", "")
    if (not CONVERSATION.fullmatch(parent) or not re.fullmatch(r"[A-Za-z0-9._:-]+", project)
            or not re.fullmatch(r"[\x21-\x7e]+", token)):
        raise ValueError("the current Antigravity conversation, project and CSRF environment are required")
    parsed = re.fullmatch(r"(localhost|\[::1\]|127(?:\.\d{1,3}){3}):([1-9]\d{0,4})", address, re.I)
    if not parsed or int(parsed[2]) > 65535:
        raise ValueError("the Antigravity language server must use a loopback address and port")
    host = "127.0.0.1" if parsed[1].lower() == "localhost" else parsed[1].strip("[]")
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError("the Antigravity language server must use a loopback address")
    return parent, project, token, host, int(parsed[2])


def save_once(path, data):
    if path.resolve() != path:
        raise ValueError("redirected intent or receipt path")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def project_text(path):
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in (REPO, QUEUE)):
        raise ValueError("title and prompt files must belong to the local project")
    return resolved.read_text(encoding="utf-8-sig")


def create(body, role, key, directory, env):
    if not KEY.fullmatch(key):
        raise ValueError("use a stable intent key with letters, digits, hyphens or underscores")
    parent, project, token, host, port = environment(env)
    if directory.resolve() != directory:
        raise ValueError("redirected intent directory")
    directory.mkdir(parents=True, exist_ok=True)
    intent = directory / f"{key}.intent.json"
    receipt = directory / f"{key}.receipt.json"
    if receipt.exists():
        raise ValueError("this intent already has a receipt; inspect the original conversation")
    raw = json.dumps(dict(body, projectId=project), ensure_ascii=False).encode("utf-8")
    try:
        save_once(intent, {"at": stamp(), "parent": parent, "projectId": project, "role": role,
                           "title": body["title"], "model": body["model"], "body_sha256": hashlib.sha256(raw).hexdigest()})
    except FileExistsError:
        raise ValueError("this intent already exists; reconcile it before any further creation") from None

    connection = http.client.HTTPConnection(host, port, timeout=30)
    try:
        connection.request("POST", ENDPOINT, body=raw, headers={
            "Content-Type": "application/json", "Connect-Protocol-Version": "1", "x-antigravity-csrf-token": token})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("unexpected HTTP status")
        result = json.loads(response.read(256_000))
        if not isinstance(result, dict):
            raise ValueError("unexpected response")
        conversation = result.get("conversation", result)
        cid = conversation.get("conversationId", conversation.get("id"))
        if not isinstance(cid, str) or not CONVERSATION.fullmatch(cid) or cid.lower() == parent.lower():
            raise ValueError("new conversation identity missing")
        if conversation.get("projectId", result.get("projectId", project)) != project:
            raise ValueError("created conversation reports a different project")
        state = next((data[key] for data in (conversation, result) for key in ("runState", "state", "status")
                      if isinstance(data.get(key), str) and re.fullmatch(r"RUN_STATE_[A-Z_]+", data[key])), "created")
        output = {"status": state, "conversation_id": cid, "model_requested": body["model"]}
        save_once(receipt, dict(output, at=stamp()))
        return output
    except (OSError, http.client.HTTPException, AttributeError, ValueError):
        raise ValueError(f"creation outcome requires reconciliation against {key}.intent.json") from None
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--prompt", required=True, type=Path)
    title = parser.add_mutually_exclusive_group(required=True)
    title.add_argument("--title")
    title.add_argument("--title-file", type=Path)
    parser.add_argument("--key", required=True, help="stable key for this authorized creation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not KEY.fullmatch(args.key):
            raise ValueError("use a stable intent key with letters, digits, hyphens or underscores")
        title = args.title if args.title_file is None else project_text(args.title_file).strip()
        body = payload(QUEUE, args.role, title, project_text(args.prompt))
        result = ({"status": "dry_run", "role": args.role, "model_requested": body["model"]} if args.dry_run
                  else create(body, args.role, args.key, INTENTS_DIR, os.environ))
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
