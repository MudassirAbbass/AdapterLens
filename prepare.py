"""Assemble independently pinned public applications under a common URL prefix."""
from pathlib import Path
import concurrent.futures
import json
import os
import subprocess
import sys
import tarfile
import time
from urllib.request import urlopen
from io import BytesIO

ROOT = Path(__file__).resolve().parent
PROJECTS = json.loads((ROOT / 'projects.json').read_text())
ASSETS = Path(os.environ.get('ASSET_DIR', ROOT / 'assets')).resolve()


def acquire(entry):
    name, commit = entry
    folder = ROOT / 'labs' / name.lower().replace('-', '_')
    folder.mkdir(parents=True, exist_ok=True)
    url = f'https://codeload.github.com/MudassirAbbass/{name}/tar.gz/{commit}'
    for attempt in range(4):
        try:
            with urlopen(url, timeout=80) as response:
                archive = response.read(4_000_000)
            with tarfile.open(fileobj=BytesIO(archive), mode='r:gz') as package:
                for member in package.getmembers():
                    if not member.isfile():
                        continue
                    filename = member.name.partition('/')[2]
                    if filename in {'.gitignore','.dockerignore','Dockerfile','render.yaml','portfolio.yaml'}:
                        continue
                    path = (folder / filename).resolve()
                    if not path.is_relative_to(folder) or member.size > 2_000_000:
                        raise ValueError(filename)
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_bytes(package.extractfile(member).read())
            break
        except (OSError,tarfile.TarError):
            if attempt==3:
                raise
            time.sleep(2**attempt)
    (folder/'__init__.py').touch()
    # Only browser-facing paths and package imports change. The numerical
    # pipeline remains a standalone Python program in its source directory.
    def edit(filename, replacements):
        path = folder / filename
        s = path.read_text(encoding='utf8')
        for a,b in replacements.items():
            if a not in s:
                raise RuntimeError(f'{name} {filename}: missing {a}')
            s=s.replace(a,b)
        path.write_text(s,encoding='utf8')
    prefix = '/'+name.lower()
    edit('studio.html',{'"/studio.':'"'+prefix+'/studio.'})
    edit('studio.js',{'fetch(path,':'fetch("'+prefix+'"+path,','"/file/':'"'+prefix+'/file/',"'/file/":"'"+prefix+'/file/'})
    edit('server.py',{
        'import app as engine':'from . import app as engine',
        'import study':'from . import fetch_assets',
        'study.review(folder, body)':'review_inference(folder, body)',
        'study.execute(root, body)':'run_inference(root, body)',
        'secure=SECURE, httponly=True':'path="'+prefix+'/", secure=SECURE, httponly=True',
        'study.ready()':'all((fetch_assets.ASSETS / f).is_file() for f in fetch_assets.FILES)',
        'study.INFO':'STUDY_INFO',
    })
    import ast
    info = next(ast.literal_eval(node.value) for node in ast.parse((folder/'study.py').read_text(encoding='utf8')).body
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id",None)=="INFO")
    with (folder/'server.py').open('a',encoding='utf8') as f:
        f.write('\nSTUDY_INFO = '+repr(info)+'\n')
    print("Prepared",name,flush=True)
    return folder


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        folders=list(pool.map(acquire,PROJECTS.items()))
    for folder in folders:
        subprocess.run([sys.executable,'fetch_assets.py'],cwd=folder,check=True,
                       env=dict(os.environ,ASSET_DIR=str(ASSETS)))
