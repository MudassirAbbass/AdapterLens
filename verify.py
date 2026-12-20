"""Check a locally built copy with HTTPS-style browser cookies."""
import tempfile,os
from pathlib import Path
from werkzeug.test import Client
from werkzeug.wrappers import Response
from urllib.parse import urljoin

def check():
    from gateway import application, PROJECTS
    origin="https://preview.example.org"
    c=Client(application,Response)
    stranger=Client(application,Response)
    def post(path,body):
        return c.post(path,base_url=origin,json=body,headers={"Origin":origin,"X-Studio":"local"})
    assert c.get(base_url=origin,path="/healthz").json=={'status':'ready','apps':11}
    assert c.get(base_url=origin,path="/").status_code==200
    for n,name in enumerate(PROJECTS,2):
        path='/'+name.lower()+'/'
        html=c.get(base_url=origin,path=path)
        assert html.status_code==200 and (path+"studio.js").encode() in html.data
        script=c.get(base_url=origin,path=path+"studio.js")
        assert (path+"file/").encode() in script.data
        config=c.get(base_url=origin,path=path+'config').json
        assert config['demo'] and not config['private']
        assert post(path+"run",{"project":n,"inputs":{}}).status_code==403
        res=post(path+'study',{"project":n})
        assert res.status_code==200,(name,res.data[:250])
        record=res.json
        key=record["id"]
        assert record["project"]==n
        assert stranger.get(base_url=origin,path=path+"run/"+key).status_code==404
        assert c.get(base_url=origin,path=path+"run/"+key).status_code==200
        if n==5:
            ticket=record["report"]["photos"][0][0]
            assert post(path+"review",{"image":ticket,"id":key,"label":"3"}).status_code==200
        with c.get(base_url=origin,path=path+"file/"+key+"/results.csv") as export:
            assert export.status_code==200 and export.data
        assert post(path+"erase",{"id":key}).json["ok"]
        print(name,'OK',flush=True)
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as root:
        os.environ["DATA_DIR"]=root
        check()

