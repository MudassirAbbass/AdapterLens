"""Local, single-user experiment studio. All runs execute fixed Python entry points."""
import argparse
import base64
import csv
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'outputs' / 'runs'
PROJECT = 2
ARTIFACTS = ['adapter.npz', 'learning.csv', 'report.json', 'responses.csv', 'run.json']
LOCK = threading.Lock()


def read(path):
    return path.read_text(encoding='utf-8-sig')


def load(path):
    return json.loads(read(path))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def configuration():
    d = load(ROOT/'prompts.json')
    return {'test':'\n'.join(d['test']), 'train':json.dumps(d['train'],ensure_ascii=False),'rank':3,'steps':120}


def number(v,low,high,kind=int):
    value=kind(v)
    if not low<=value<=high:
        raise ValueError(f'Expected a value between {low} and {high}')
    return str(value)


def prepare(n, arg, cwd):
    args = []
    train = json.loads(arg['train'])
    test = [s.strip() for s in arg['test'].splitlines() if s.strip()]
    if not (1 <= len(train) <= 48 and 1 <= len(test) <= 64 and all((isinstance(x, list) and len(x) == 3 and all((isinstance(z, str) and z.strip() for z in x)) for x in train))):
        raise ValueError('Supply 1 to 48 training triples and 1 to 64 test prompts')
    if any((len(p.split()) > 128 for p in test + [t[0] for t in train])):
        raise ValueError('128 words maximum per prompt')
    write(cwd / 'prompts.json', dict(train=train, test=test))
    args = ['--prompts', str(cwd / 'prompts.json')]
    args+=['--rank',number(arg['rank'],1,24),'--steps',number(arg['steps'],1,500)]
    return args


def invoke(n,cwd,args):
    proc=subprocess.run([sys.executable,str(ROOT/'main.py'),'--out',str(cwd/'result'),*args],
        cwd=cwd,capture_output=True,encoding='utf8',timeout=1800,env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1'))
    if proc.returncode:
        raise ValueError((proc.stderr.strip() or 'Run failed').splitlines()[-1][:400])


def directory(key):
    if not re.fullmatch(r'\d{14}-[0-9a-f]{12}',key):
        raise ValueError('Invalid run')
    return RUNS/key


def describe(cwd):
    meta=load(cwd/'record.json')
    folder=cwd/'result'
    data=load(folder/'report.json')
    files=sorted(p.name for p in folder.iterdir() if p.name in ARTIFACTS)
    return dict(**meta,report=data,files=files)


def execute(n,arg):
    key=time.strftime('%Y%m%d%H%M%S')+'-'+secrets.token_hex(6)
    cwd=directory(key)
    cwd.mkdir(parents=True)
    args=prepare(n,arg,cwd)
    invoke(n,cwd,args)
    write(cwd/'result/run.json',dict(project=PROJECT, created=time.strftime('%Y-%m-%d %H:%M:%S'),
        arguments=[str(a).replace(str(cwd),'.') for a in args],python=sys.version.split()[0]))
    record=dict(project=n,id=key,created=time.strftime('%Y-%m-%d %H:%M:%S'))
    write(cwd/'record.json',record)
    return describe(cwd)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,data,mime='application/json',code=200,name=None):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if name:
            self.send_header('Content-Disposition',f'attachment; filename="{name}"')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def valid(self):
        host='127.0.0.1:'+str(self.server.server_port)
        return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host

    def do_GET(self):
        if not self.valid():
            return self.send({},code=403)
        path=urlsplit(self.path).path
        try:
            if path in ('/','/studio.js','/studio.css'):
                file=ROOT/('studio.html' if path=='/' else path[1:])
                return self.send(file.read_bytes(),{'.html':'text/html','.js':'text/javascript','.css':'text/css'}[file.suffix]+'; charset=utf-8')
            if path=='/config':
                return self.send(dict(defaults=configuration(),sample=load(ROOT/'example-results/report.json'),history=[load(p) for p in sorted(RUNS.glob('*/record.json'),reverse=True)[:80]]))
            if path.startswith('/run/'):
                return self.send(describe(directory(path[5:])))
            if path.startswith('/file/'):
                _,_,key,name=path.split('/')
                cwd=directory(key)
                if name in ARTIFACTS:
                    return self.send((cwd/'result'/name).read_bytes(),'application/octet-stream',name=name)
        except (ValueError,OSError,KeyError,IndexError):
            pass
        self.send({},code=404)

    def do_POST(self):
        if not self.valid() or self.headers.get('Content-Type')!='application/json' or self.headers.get('X-Studio')!='local':
            return self.send({},code=403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=48*1024*1024:
                raise ValueError('Limit combined uploads to 32 MB')
            body=json.loads(self.rfile.read(size))
            with LOCK:
                if self.path=='/run':
                    project=int(body['project'])
                    if project != PROJECT:
                        raise ValueError('Unknown project')
                    result=execute(project,body['inputs'])
                else:
                    return self.send({},code=404)
            self.send(result)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,subprocess.TimeoutExpired) as err:
            self.send({'error':str(err)[:500]},code=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--no-browser',action='store_true')
    opts=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',opts.port), Handler) as http:
        url='http://127.0.0.1:'+str(http.server_port)+'/'
        print('AdapterLens running at',url,'\nPress Ctrl+C to exit.',flush=True)
        if not opts.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
