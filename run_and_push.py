#!/usr/bin/env python3
"""
Run garment-vision-eval on this Mac, commit the measured results, then create the GitHub repo and push.

    cd ~/Downloads/garment-vision-eval && python3 run_and_push.py            # full run
    python3 run_and_push.py --max-images 6000                                # quicker run
    python3 run_and_push.py --push-only                                      # push what is committed

  1. .venv + dependencies (first time ~3-5 min)
  2. python -m gve.run   (download dataset + models, curate, train, evaluate, export; ~20-40 min on Apple Silicon)
  3. pytest
  4. commit results/, README.md, models/*.onnx
  5. you paste a GitHub token and confirm the account; repo created (public by default) and pushed
"""
import base64
import getpass
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
PY = VENV / "bin" / "python"
REPO = "garment-vision-eval"
DESC = ("Garment attribute recognition, evaluation-first: leakage-free curation, CLIP/SigLIP zero-shot vs linear "
        "probe vs fine-tuned ResNet-18, calibration, robustness, CI regression gate, ONNX + FastAPI + Docker.")
TOPICS = ["computer-vision", "vision-language-models", "clip", "siglip", "pytorch", "model-evaluation",
          "regression-testing", "onnx", "fashion", "diffusion-models"]
AUTHOR = ["-c", "user.name=Chrish Pep Felix A", "-c", "user.email=chrishpepfelixa@gmail.com"]
TRAILER = ("\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01DVp71MJqKBK4sk34js4Jfb")


def sh(cmd, check=True):
    r = subprocess.run(cmd, cwd=HERE, text=True)
    if check and r.returncode:
        raise SystemExit(f"Step failed: {' '.join(map(str, cmd))}")
    return r.returncode


def api(method, path, token, body=None):
    req = urllib.request.Request("https://api.github.com" + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    for k, v in {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "gve-push"}.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except urllib.error.URLError as e:
        return 0, {"message": f"cannot reach api.github.com ({e.reason})"}


push_only = "--push-only" in sys.argv
extra = [a for a in sys.argv[1:] if a != "--push-only"]
ok = True
if not push_only:
    if not PY.exists():
        print("Creating virtual environment...")
        sh([sys.executable, "-m", "venv", str(VENV)])
        sh([str(PY), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    print("Installing/checking dependencies (first time: a few minutes)...")
    sh([str(PY), "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    print("\n==================== python -m gve.run " + " ".join(extra))
    run_code = sh([str(PY), "-m", "gve.run", *extra], check=False)
    print("\n==================== tests")
    test_code = sh([str(PY), "-m", "pytest", "-q"], check=False)
    ok = run_code == 0 and test_code == 0
    print(f"\nrun: {'OK' if run_code == 0 else 'FAILED (see above)'}   tests: {'OK' if test_code == 0 else 'FAILED'}")
    if (HERE / "results" / "metrics.json").exists():
        sh(["git", "add", "README.md", "results", "models/garment_resnet18.onnx",
            "models/garment_resnet18.labels.json"], check=False)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=HERE).returncode:
            sh(["git", *AUTHOR, "commit", "-q", "-m", "Measured results from a full run" + TRAILER])
            print("committed results")

if not ok and input("\nSome steps failed. Push anyway? [y/N]: ").strip().lower() != "y":
    raise SystemExit("Stopped before pushing. Send the output above to Claude.")

token = getpass.getpass("\nPaste GitHub token (hidden): ").strip()
s, user = api("GET", "/user", token)
if s != 200:
    raise SystemExit(f"Token rejected ({s}): {user.get('message')}")
login = user["login"]
print(f"Authenticated as {login}")
public = input(f"Make {REPO} public? [Y/n]: ").strip().lower() != "n"
if input(f"Create/update {'PUBLIC' if public else 'PRIVATE'} repo {login}/{REPO} and push? [y/N]: ").strip().lower() != "y":
    raise SystemExit("Stopped. Nothing was pushed.")
s, info = api("GET", f"/repos/{login}/{REPO}", token)
if s == 404:
    s, info = api("POST", "/user/repos", token, {"name": REPO, "private": not public, "description": DESC})
    if s not in (200, 201):
        raise SystemExit(f"Could not create repo ({s}): {info.get('message')}")
api("PATCH", f"/repos/{login}/{REPO}", token, {"description": DESC})
api("PUT", f"/repos/{login}/{REPO}/topics", token, {"names": TOPICS})
hdr = base64.b64encode(f"x-access-token:{token}".encode()).decode()
r = subprocess.run(["git", "-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {hdr}", "push", "-q",
                    f"https://github.com/{login}/{REPO}.git", "main"], cwd=HERE, text=True, capture_output=True)
if r.returncode:
    raise SystemExit("git push failed:\n" + (r.stderr or r.stdout).replace(token, "<hidden>"))
print(f"\npushed https://github.com/{login}/{REPO}\nDelete the token at github.com/settings/tokens.")
