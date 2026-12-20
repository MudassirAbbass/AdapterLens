"""Public previews. One service, independent asset paths and run catalogs."""
import os
from pathlib import Path
import json
import threading
import importlib
import subprocess
import sys
from flask import Flask, redirect, send_file, jsonify, abort, request
from werkzeug.middleware.dispatcher import DispatcherMiddleware

ROOT = Path(__file__).resolve().parent
PROJECTS = json.loads((ROOT / "projects.json").read_text())
os.environ.update(PUBLIC_DEMO="1", WORKSPACE_KEY="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", PYTHONUTF8="1",
                  ASSET_DIR=os.environ.get("ASSET_DIR", str(ROOT/"assets")))
os.environ.setdefault("SECURE_COOKIES", "1")
DATA = Path(os.environ.get("DATA_DIR", ROOT/"sessions")).resolve()
BUSY = threading.BoundedSemaphore(1)
home = Flask(__name__,static_folder=None)
mounts = {}
services = {}


def compute(folder, root, body, mode="study"):
    """A worker exits after each request so previous models release their memory."""
    if not BUSY.acquire(timeout=1):
        abort(503, "Another model is running. Please retry in a few seconds.")
    try:
        proc = subprocess.run([sys.executable,str(ROOT/"worker.py"),str(folder),str(root),mode],
                              cwd=folder,input=json.dumps(body),encoding="utf8",
                              capture_output=True,timeout=90)
        if proc.returncode:
            raise ValueError("Model could not run")
        key = proc.stdout.strip()
        if not key.isascii() or not key.replace("-","").isalnum():
            raise ValueError("Invalid result")
        directory = root if mode=="review" else root/key
        return json.loads((directory/"study.json").read_bytes())
    finally:
        BUSY.release()


def guard():
    allowed = {"/","/config","/studio.css","/studio.js","/healthz","/study","/erase","/review"}
    if request.path not in allowed and not request.path.startswith(("/file/","/run/")):
        abort(403)
    if request.content_length and request.content_length > 32768:
        abort(413)


def mount(name):
    slug=name.lower()
    module=importlib.import_module("labs."+slug.replace("-","_")+".server")
    module.STORE=DATA/slug
    module.web.config["MAX_CONTENT_LENGTH"]=32768
    module.web.json.sort_keys=False
    module.run_inference=lambda root,body: compute(module.ROOT,root,body)
    module.review_inference=lambda root,body: compute(module.ROOT,root,body,"review")
    module.web.before_request(guard)
    mounts["/"+slug] = module.web
    services[slug] = module


for project in PROJECTS:
    mount(project)


@home.get("/")
def index():
    response=send_file(ROOT/"index.html")
    response.headers["Content-Security-Policy"]="default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    return response


@home.get("/healthz")
def health():
    ready = all(all((s.fetch_assets.ASSETS/f).is_file() for f in s.fetch_assets.FILES)
                for s in services.values())
    return jsonify(status="ready" if ready else "missing assets",apps=len(services)),200 if ready else 503


application = DispatcherMiddleware(home,mounts)
if __name__=="__main__":
    from waitress import serve
    serve(application, host=os.environ.get("HOST","127.0.0.1"),port=int(os.environ.get("PORT",8080)),
          threads=6, max_request_body_size=32768,channel_timeout=120,expose_tracebacks=False)
