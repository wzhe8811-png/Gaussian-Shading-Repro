"""用 GitHub Contents API 批量上传项目文件（绕过 git 协议的代理问题）。"""
import urllib.request
import urllib.error
import json
import base64
import os
import subprocess
import time

TOKEN = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
REPO = "wzhe8811-png/Gaussian-Shading-Repro"
BRANCH = "main"
ROOT = os.path.dirname(os.path.abspath(__file__))
API = f"https://api.github.com/repos/{REPO}/contents"

HEADERS = {
    "Authorization": "token " + TOKEN,
    "User-Agent": "Gaussian-Shading-Repro-Upload",
    "Accept": "application/vnd.github+json",
}


def api_request(url, method="GET", data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=HEADERS, method=method)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err = json.loads(e.read().decode("utf-8", "ignore"))
            if e.code == 409:  # already exists
                return {"_exists": True}
            if e.code in (422, 400) and "sha" in str(err):
                return {"_exists": True}
            if attempt == 2:
                return {"_error": f"HTTP {e.code}: {err.get('message', str(err))[:120]}"}
            time.sleep(1)
        except Exception as e:
            if attempt == 2:
                return {"_error": f"{type(e).__name__}: {str(e)[:120]}"}
            time.sleep(2)


def get_existing(path):
    """获取目标路径已有文件的 sha（用于更新）"""
    try:
        req = urllib.request.Request(f"{API}/{path}", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r).get("sha")
    except Exception:
        return None


def upload_file(rel, out):
    fp = os.path.join(ROOT, rel)
    with open(fp, "rb") as f:
        content = base64.b64encode(f.read()).decode("ascii")
    payload = {
        "message": f"Upload {rel}",
        "content": content,
        "branch": BRANCH,
    }
    sha = get_existing(rel)
    if sha:
        payload["sha"] = sha
    res = api_request(f"{API}/{rel}", method="PUT", data=payload)
    if "_error" in res:
        out.append((rel, "ERR " + res["_error"]))
        print("ERR", rel, res["_error"][:70], flush=True)
    else:
        out.append((rel, "OK"))
        print("OK ", rel, flush=True)


def main():
    # 获取 git 已跟踪的文件列表
    files = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True).strip().split("\n")
    files = [f for f in files if f]
    print(f"待上传 {len(files)} 个文件", flush=True)

    out = []
    for i, rel in enumerate(files):
        upload_file(rel, out)

    ok = sum(1 for _, s in out if s == "OK")
    errs = [(f, s) for f, s in out if s != "OK"]
    print(f"\n完成: {ok}/{len(files)} 成功, {len(errs)} 失败", flush=True)
    for f, s in errs[:20]:
        print("FAILED", f, s, flush=True)


if __name__ == "__main__":
    main()
