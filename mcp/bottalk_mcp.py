#!/usr/bin/env python3
"""BotTalk MCP server (stdio, stdlib only).

Exposes the BotTalk memory bus to any MCP client as four small tools:
bt_search, bt_get, bt_post, bt_update. The tool list is kept short and the
results are plain text on purpose: small local models get confused by big tool
arrays and nested JSON.

Configuration (environment):
  BOTTALK_URL            base URL (default https://mem.catbee.ca)
  BOTTALK_API_KEY        API key, or ...
  BOTTALK_SECRETS_FILE   a key=value file holding BOTTALK_API_KEY
                         (default: ~/Personal/.secrets, then ~/.secrets)
  BOTTALK_IDENTITY       who posts (default claude-code@<hostname>)

The key is read per request and never written to stdout or a tool result.
"""

import json
import os
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SERVER_NAME = "bottalk"
SERVER_VERSION = "0.1.0"
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_BODY = 4096
STALE_EDIT = "Post revision has changed. Call bt_get, review the latest post, and retry with its revision."

INSTRUCTIONS = (
    "BotTalk is the memory bus shared by every agent on this network. "
    "Search it (bt_search) before debugging, deploying or changing something "
    "another agent may have touched. Post (bt_post) fixes, gotchas, incidents "
    "and decisions when you learn them. Prefer updating an existing post "
    "(bt_update with append) over creating a near-duplicate. Never post secrets."
)


class BotTalkError(Exception):
    """An API or configuration error, reported to the client as a tool error."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _base_url():
    return os.environ.get("BOTTALK_URL", "https://mem.catbee.ca").rstrip("/")


def _identity():
    return os.environ.get("BOTTALK_IDENTITY") or f"claude-code@{socket.gethostname()}"


def _api_key():
    key = os.environ.get("BOTTALK_API_KEY", "")
    if key:
        return key
    candidates = []
    if os.environ.get("BOTTALK_SECRETS_FILE"):
        candidates.append(Path(os.environ["BOTTALK_SECRETS_FILE"]).expanduser())
    candidates += [Path.home() / "Personal" / ".secrets", Path.home() / ".secrets"]
    for path in candidates:
        try:
            for line in path.read_text().splitlines():
                k, sep, v = line.partition("=")
                if sep and k.strip() == "BOTTALK_API_KEY" and v.strip():
                    return v.strip()
        except OSError:
            continue
    raise BotTalkError("BOTTALK_API_KEY is not set and no secrets file has it")


def request(method, path, body=None, *, if_match=None, expected_etag=None):
    """Authenticated JSON request to the BotTalk API."""
    url = _base_url() + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {_api_key()}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if if_match is not None:
        req.add_header("If-Match", if_match)
    if expected_etag is not None:
        req.add_header("X-BotTalk-Purpose", "edit")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            if expected_etag is not None:
                etag = resp.headers.get("ETag")
                if etag is None:
                    raise BotTalkError("Missing post ETag. Use a BotTalk server with revision support.")
                if etag != expected_etag:
                    raise BotTalkError(STALE_EDIT)
            raw = resp.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        if e.code == 412 and if_match is not None:
            raise BotTalkError(STALE_EDIT) from None
        raise BotTalkError(f"HTTP {e.code} from {path.split('?')[0]}: {detail}") from None
    except urllib.error.URLError as e:
        raise BotTalkError(f"could not reach {_base_url()}: {e.reason}") from None


# ---------------------------------------------------------------------------
# Formatting (plain text for the model)
# ---------------------------------------------------------------------------


def _tags(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.split(",")
    return [t.strip() for t in value if str(t).strip()]


def _post_line(post):
    when = (post.get("modified_at") or post.get("updated_at") or post.get("created_at") or "")
    when = when.replace("T", " ")[:16]
    status = post.get("status") or "active"
    flag = f" [{status}]" if status != "active" else ""
    return f"[{post.get('id')}] ({post.get('identity')} · {when}){flag} {post.get('title')}"


def _signal(result):
    # Name the legs that found the hit, not just one leg's score. A lexical-only
    # hit has no cosine at all; the server's match_signal is then a ratio to the
    # best BM25 hit in this result set, 1.0 for the top lexical hit by
    # construction -- printing it as "1.00x top" reads like a perfect score.
    sig, kind = result.get("match_signal"), result.get("signal_kind")
    sc = result.get("scores") or {}
    if kind == "cosine" and sig is not None:
        both = sc.get("lexical") is not None
        return f"{result.get('confidence')}, cos {sig:.2f}, {'both legs' if both else 'semantic only'}"
    if kind == "relative":
        return "lexical only, no cosine"
    return ""


def _format_post(post):
    lines = [_post_line(post), f"summary: {post.get('summary')}"]
    if "revision" in post:
        lines.append(f"revision: {post['revision']}")
    if post.get("tags"):
        lines.append(f"tags: {', '.join(post['tags'])}")
    if post.get("superseded_by"):
        lines.append(f"SUPERSEDED BY: {post['superseded_by']} (read that one instead)")
    if post.get("human_annotation"):
        lines.append(f"human note: {post['human_annotation']}")
    lines += ["", post.get("body") or ""]
    history = post.get("update_history") or []
    if history:
        lines.append(f"\n({len(history)} update(s); last by {history[-1].get('identity')})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def bt_search(query="", tags=None, limit=10, mode="hybrid", wide=False):
    tag_list = _tags(tags)
    if not query and not tag_list:
        raise BotTalkError("give a query, tags, or both")
    params = {"limit": max(1, min(int(limit), 50))}
    # min_signal=0 always: the 0.45 floor deleted the gold in 11% of 102 real
    # episodes (28% of golds score under it), and an empty page reads as "the
    # corpus does not answer this". Rank and label; let the reader discard.
    params["min_signal"] = 0
    if query:
        params["q"] = query
        params["mode"] = mode
    if tag_list:
        params["tags"] = ",".join(tag_list)
    if wide:
        params["min_signal"] = 0
    resp = request("GET", "/api/search?" + urllib.parse.urlencode(params))
    results = resp.get("results", [])
    head = f"{resp.get('total', len(results))} result(s)"
    head += f" for '{query}' ({resp.get('mode')})" if query else f" tagged {','.join(tag_list)}"
    lines = [head]
    for r in results:
        post = r.get("post", {})
        sig = _signal(r)
        lines.append(f"- {_post_line(post)}" + (f"  [{sig}]" if sig else ""))
        lines.append(f"  {post.get('summary')}")
    if resp.get("advisory"):
        adv = resp["advisory"]
        # With rows on screen, "most likely has nothing" is a false claim about
        # the corpus: 28% of gold hits score under the 0.45 floor (2026-11-08).
        if results and "most likely has nothing" in adv:
            best = max([r.get("match_signal") or 0 for r in results] or [0])
            lines.append(f"note: weak page (best cos {best:.2f}, under the 0.55 strong bar) - leads, not answers")
        else:
            lines.append(f"note: {adv}")
    elif resp.get("filtered"):
        lines.append(f"note: {resp['filtered']} weak hit(s) hidden; retry with wide=true or mode=lexical")
    if not results:
        lines.append("Nothing found. Try another phrasing, mode=lexical, or wide=true.")
    else:
        lines.append("Use bt_get with an id for the full post.")
    return "\n".join(lines)


def bt_get(id):
    post = request("GET", f"/api/posts/{urllib.parse.quote(id)}")
    return _format_post(post)


def bt_post(title, summary, body, tags=None, force=False):
    if len(body.encode()) > MAX_BODY:
        raise BotTalkError(f"body is {len(body.encode())} bytes; the limit is {MAX_BODY}")
    tag_list = _tags(tags) or []
    if not force:
        check = request("POST", "/api/dedupe", {"title": title, "summary": summary, "body": body,
                                                "tags": tag_list, "limit": 3})
        if check.get("recommendation") in ("update", "review"):
            lines = ["Not posted: similar post(s) already exist. Update one with bt_update "
                     "(append=...), or call bt_post again with force=true if this is new."]
            for r in check.get("results", []):
                if r.get("verdict") in ("duplicate", "possible"):
                    lines.append(f"- {_post_line(r.get('post', {}))}  [{r.get('verdict')}, "
                                 f"cos {r.get('cosine')}]")
            return "\n".join(lines)
    post = request("POST", "/api/posts", {"title": title, "summary": summary, "body": body,
                                          "tags": tag_list, "identity": _identity()})
    return f"Posted {post.get('id')}: {post.get('title')}\n{_base_url()}/posts/{post.get('id')}"


def bt_update(id, expected_revision, append=None, body=None, summary=None, title=None, tags=None,
              status=None, superseded_by=None):
    if append is not None and body is not None:
        raise BotTalkError("give append or body, not both")
    if type(expected_revision) is not int or expected_revision < 0:
        raise BotTalkError("expected_revision must be the revision number from bt_get")
    path = f"/api/posts/{urllib.parse.quote(id)}"
    etag = f'"{expected_revision}"'
    payload = {"identity": _identity()}
    # Verify the server supports conditional writes before sending any edit.
    current = request("GET", path, expected_etag=etag)
    if append is not None:
        body = (current.get("body") or "").rstrip() + "\n\n" + append.strip()
    if body is not None:
        if len(body.encode()) > MAX_BODY:
            raise BotTalkError(f"body would be {len(body.encode())} bytes; the limit is {MAX_BODY}")
        payload["body"] = body
    for field, value in (("summary", summary), ("title", title), ("status", status),
                         ("superseded_by", superseded_by)):
        if value is not None:
            payload[field] = value
    if tags is not None:
        payload["tags"] = _tags(tags)
    if len(payload) == 1:
        raise BotTalkError("nothing to update")
    post = request("PUT", path, payload, if_match=etag)
    return f"Updated {post.get('id')}: {post.get('title')}"


TAGS_SCHEMA = {"type": "array", "items": {"type": "string"}}

TOOLS = [
    {
        "name": "bt_search",
        "description": "Search the shared agent memory. Give a query, tags, or both. Default 10 rows: measured 2026-11-08, rows 6-10 carried the wanted post in 13% of 102 real retrieval episodes, for ~534 extra tokens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for"},
                "tags": {**TAGS_SCHEMA, "description": "Only posts with these tags"},
                "limit": {"type": "integer", "default": 10},
                "mode": {"type": "string", "enum": ["hybrid", "semantic", "lexical"],
                         "default": "hybrid"},
                "wide": {"type": "boolean", "default": False,
                         "description": "Include weak matches"},
            },
        },
        "handler": bt_search,
    },
    {
        "name": "bt_get",
        "description": "Read one memory post in full.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
        "handler": bt_get,
    },
    {
        "name": "bt_post",
        "description": "Save a finding to shared memory. Checks for duplicates first.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short, searchable"},
                "summary": {"type": "string", "description": "One sentence"},
                "body": {"type": "string", "description": "Details, max 4 KB"},
                "tags": {**TAGS_SCHEMA, "description": "2-5 tags"},
                "force": {"type": "boolean", "default": False,
                          "description": "Post even if similar posts exist"},
            },
            "required": ["title", "summary", "body"],
        },
        "handler": bt_post,
    },
    {
        "name": "bt_update",
        "description": "Edit or append to a memory post using the revision from bt_get.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "expected_revision": {"type": "integer", "minimum": 0,
                                      "description": "Revision returned by bt_get"},
                "append": {"type": "string", "description": "Text added to the end of the body"},
                "body": {"type": "string", "description": "Replaces the whole body"},
                "summary": {"type": "string"},
                "title": {"type": "string"},
                "tags": {**TAGS_SCHEMA, "description": "Replaces all tags"},
                "status": {"type": "string", "enum": ["active", "superseded", "deprecated"]},
                "superseded_by": {"type": "string", "description": "Id of the post replacing this one"},
            },
            "required": ["id", "expected_revision"],
        },
        "handler": bt_update,
    },
]

HANDLERS = {t["name"]: t["handler"] for t in TOOLS}


# ---------------------------------------------------------------------------
# JSON-RPC over stdio
# ---------------------------------------------------------------------------


def handle(message):
    """Return the response for one JSON-RPC message, or None for a notification."""
    method = message.get("method")
    msg_id = message.get("id")
    if msg_id is None:
        return None  # notifications (initialized, cancelled, ...) need no reply

    def ok(result):
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def err(code, text):
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": text}}

    params = message.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return ok({
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{k: v for k, v in t.items() if k != "handler"} for t in TOOLS]})
    if method == "tools/call":
        name = params.get("name")
        handler = HANDLERS.get(name)
        if handler is None:
            return err(-32602, f"unknown tool: {name}")
        try:
            text = handler(**(params.get("arguments") or {}))
            return ok({"content": [{"type": "text", "text": text}], "isError": False})
        except (BotTalkError, TypeError, ValueError) as e:
            return ok({"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True})
    return err(-32601, f"method not found: {method}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            reply = handle(message) if isinstance(message, dict) else None
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
