"""删除误上传到 GitHub 的 .pyc 编译缓存文件。"""
import urllib.request
import json
import subprocess

TOKEN = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
REPO = "wzhe8811-png/Gaussian-Shading-Repro"
API = f"https://api.github.com/repos/{REPO}/contents"
HEADERS = {"Authorization": "token " + TOKEN, "User-Agent": "cleanup",
           "Accept": "application/vnd.github+json"}


def req(url, method="GET", data=None):
    body = json.dumps(data).encode() if data else None
    r = urllib.request.Request(url, data=body, headers=HEADERS, method=method)
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.load(resp)


def list_all(path=""):
    try:
        items = req(f"{API}/{path}")
        if isinstance(items, dict):
            return []
        out = []
        for it in items:
            if it["type"] == "dir":
                out += list_all(it["path"])
            elif it["name"].endswith(".pyc") or "__pycache__" in it["path"]:
                out.append(it)
        return out
    except Exception:
        return []


def main():
    pycs = list_all()
    print(f"找到 {len(pycs)} 个待删除文件", flush=True)
    for it in pycs:
        try:
            req(f"{API}/{it['path']}", method="DELETE",
                data={"message": f"Remove cache {it['path']}",
                      "sha": it["sha"], "branch": "main"})
            print("DEL", it["path"], flush=True)
        except Exception as e:
            print("ERR", it["path"], str(e)[:60], flush=True)
    print(f"DONE 删除 {len(pycs)} 个", flush=True)


if __name__ == "__main__":
    main()
