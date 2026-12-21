"""Single-presenter loopback server. No access to arbitrary files or shell commands."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread,Lock
import traceback, secrets, mimetypes, json
import os, sys, webbrowser
import engine as e
import spatial
import metro
from library import shape
from road_directions import illustration

models=e.load()
if e.PACKAGED:
    allowed=set(e.PLAN)
    samples={}
else:
    import catalog
    allowed={k for k,v in json.loads((e.HERE/'library.js').read_text()[len('const library='):-1]).items() if v['kind']=='crop'}
    samples={r['key']:r for r in e.read(e.HERE/'samples/index.json')}
state={}
guard=Lock()
port=int(os.environ.get('ATLUS_PORT','8765'))

def generated(spec):
    if spec.get('generator')=='grown':
        import street_map
        return street_map.scenario(spec)
    if spec.get('generator')=='city':
        import city
        return city.scenario(spec)
    if spec.get('generator')=='metro':
        return metro.scenario(spec)
    if spec.get('generator')=='spatial':
        return spatial.scenario(spec)
    family,side,width,number=spec['family'],spec['side'],float(spec['km']),spec['seed']
    if family not in e.FAMILIES or not 5<=side<=25 or width not in (1,2.5,4,5) or not 0<=number<=999999:
        raise ValueError('Invalid layout settings')
    return e.generate(family,side,width,number,spec.get('redundancy',.8),
                      spec.get('crossings'),spec.get('one_way',.02))

def display(g,row,domain,pattern):
    data=shape(g)
    if 'id' in row or row['kind']=='catalog':return data
    data['km']=row['km']
    data['paths']=illustration(g,domain,pattern)
    data['directions']={i:-1 if g.arcs[r.arcs[0]].reverse else 1
                        for i,r in enumerate(g.roads) if len(r.arcs)==1}
    if row['kind'] in ('city','grown'):
        return dict(data,crossings=row['info']['bridges'],stats=row['info'])
    if row['kind'] in ('spatial','metro'):
        return dict(data,crossings=row['info']['orbital'],stats=row['info'])
    design=row['design']
    # In the original generator, the split is between columns or between rings.
    side=design['side']
    def rank(i):
        x,y=g.nodes[i]
        return x*x+y*y if design['family']=='radial' else x
    inner=set(sorted(range(len(g.nodes)),key=rank)[:side*(side//2)])
    data['crossings']=[i for i,r in enumerate(g.roads) if (r.u in inner)!=(r.v in inner)]
    return data

def evaluate(spec):
    try:
        pattern=spec['pattern']
        level=spec['level']
        if pattern not in e.score.PATTERNS or level not in (0,4):raise ValueError()
        k=spec['key']
        if k=='new':
            r=generated(spec)
        elif k in allowed:
            r=e.PLAN[k]
            if pattern!=r['pattern']: raise ValueError('Wrong scenario')
        elif k in samples:
            r=catalog.scenario(k,samples[k]['km'])
            if pattern!=r['pattern']:raise ValueError('Wrong scenario')
        else: raise ValueError('Unknown map')
        if k in samples:
            g,d=catalog.network(r)
            if g.digest!=samples[k]['graph']:raise ValueError('Road file has changed')
        else:g,d=e.network(r)
        n=r['loads'][level]
        state.update(stage='Preparing routes and scoring',offered=n,area=d.km2,shape=display(g,r,d,pattern))
        pred=e.predict(models,g,d,pattern,n)
        state.update(**pred,stage='Building SUMO network')
        def progress(now,end):
            state.update(stage='Running SUMO',progress=[now,end])
        ref=e.simulate(g,d,pattern,n,r['seeds'][0],progress)
        state.update(stage='Complete',ref=ref,done=True)
    except Exception as exc:
        traceback.print_exc()
        state.update(stage='Run failed',error=str(exc)[:190] or 'Try another layout',done=True)

class API(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,data,status=200,mime='application/json'):
        body=data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:self.wfile.write(body)
        except ConnectionError:pass
    def do_GET(self):
        if self.path=='/status':
            snapshot=state.copy()
            if 'shape' in snapshot:snapshot.pop('shape')
            return self.send(snapshot)
        if self.path=='/shape':return self.send(state.get('shape'))
        name='index.html' if self.path=='/' else self.path[1:]
        if name in ('index.html','style.css','app.js','metro.js','library.js','profiles.json','benchmark.js','directions.js','context.js','samples.js'):
            return self.send((e.HERE/name).read_bytes(),mime=mimetypes.guess_type(name)[0]+'; charset=utf-8')
        self.send({},404)
    def do_POST(self):
        host=self.headers.get('Host','')
        if (self.path not in ('/start','/preview','/distribution','/growth') or host.split(':')[0] not in ('127.0.0.1','localhost')
                or self.headers.get('Origin')!='http://'+host or self.headers.get('Content-Type')!='application/json'):
            return self.send({},403)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<8192:raise ValueError()
            spec=json.loads(self.rfile.read(size))
            if not isinstance(spec,dict):raise ValueError()
            if self.path=='/distribution':
                import street_map
                return self.send(street_map.distribution(spec))
            if self.path=='/growth':
                import street_map
                row=street_map.scenario(spec)
                street_map.network(row)
                # Coordinates from the frozen generator's quarter-budget snapshots.
                return self.send([[[[round(x-1250,1),round(y-1250,1)] for x,y in road]
                                   for road in stage] for stage in row['stages']])
            if self.path=='/preview':
                row=generated(spec)
                g,d=e.network(row)
                pattern,level=spec.get('pattern','distributed'),spec.get('level',0)
                if pattern not in e.score.PATTERNS or level not in (0,4):raise ValueError()
                return self.send(dict(area=d.km2,**display(g,row,d,pattern)))
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            reason='Reduce one-way roads or add more links to keep all nodes reachable.' if 'Insufficient redundant' in str(exc) else 'Invalid design. Check the seed and network size.'
            return self.send({'error':reason},400)
        with guard:
            if state and not state.get('done'):return self.send({'error':'A run is in progress. Please wait.'},409)
            state.clear()
            state.update(stage='Loading network',id=secrets.token_hex(6))
            Thread(target=evaluate,args=(spec,),daemon=True).start()
            self.send({'id':state['id']})

if __name__=='__main__':
    if '--open' in sys.argv:
        import urllib.request
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/status',timeout=1) as response:
                json.load(response)
        except OSError: pass
        else:
            webbrowser.open(f'http://127.0.0.1:{port}/')
            sys.exit()
    server=ThreadingHTTPServer((os.environ.get('ATLUS_BIND','127.0.0.1'),port),API)
    print(f'Atlus ready at http://127.0.0.1:{port}',flush=True)
    if '--open' in sys.argv:webbrowser.open(f'http://127.0.0.1:{port}/')
    server.serve_forever()
