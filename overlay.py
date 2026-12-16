"""Local browser and CLI for the orthogonal phase-stepping simulator."""
import argparse
import json
import secrets
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'experiments/052_workstation'))
import station as lab

def serve(openpage=True):
    # Local random capability and same-origin checks. No user-selected files are served.
    guard=threading.RLock()
    state={'status':'idle'};last=[time.monotonic()]
    prefix='/'+secrets.token_urlsafe(27)+'/'
    def perform(body):
        try:
            if body.get('kind')=='lab':
                def progress(message):
                    with guard:state.update(message=message)
                result=lab.run(body.get('config'),progress)
                with guard:
                    state.clear();state.update(result);last[0]=time.monotonic()
                return
            raise ValueError("Unknown task")
        except Exception as e:
            outcome={'status':'failed','message':str(e) if isinstance(e,ValueError) else '运行失败，请检查终端信息'}
            print('Workstation:',repr(e),flush=True)
        with guard:
            state.clear();state.update(outcome);last[0]=time.monotonic()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def route(self):
            path=urllib.parse.urlsplit(self.path)
            if self.headers.get('Host')!=host or not path.path.startswith(prefix):return None
            last[0]=time.monotonic()
            return path.path[len(prefix):]
        def send(self,b,kind='application/json; charset=utf-8',status=200,extra=None):
            if not isinstance(b,bytes):b=json.dumps(b,ensure_ascii=False,allow_nan=False).encode('utf8')
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; base-uri 'none'; form-action 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'self'; frame-src 'self'; frame-ancestors 'self'; object-src 'none'")
            if extra:self.send_header(*extra)
            self.send_header('Content-Length',str(len(b)));self.end_headers()
            try:self.wfile.write(b)
            except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
        def do_GET(self):
            r=self.route()
            if r is None:return self.send({},status=404)
            if r.startswith('lab/'):return lab.get(self,r)
            if r=='':return self.send(lab.page(),'text/html; charset=utf-8')
            if r=='session':
                with guard:return self.send(dict(state))
            return self.send({},status=404)
        def do_POST(self):
            r=self.route()
            if r not in ['run','exit'] or self.headers.get('Origin')!=origin or self.headers.get('X-Overlay')!='1' or self.headers.get_content_type()!='application/json':
                return self.send({},status=403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 1<=size<=4096:raise ValueError
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict):raise ValueError
            except (ValueError,OverflowError):return self.send({},status=400)
            with guard:
                if state['status']=='running':return self.send({'message':'当前算例仍在运行。'},status=409)
                if r=='exit':
                    self.send({});threading.Thread(target=self.server.shutdown,daemon=True).start();return
                state.clear();state.update(status='running',kind=body.get('kind'),started=time.time())
                threading.Thread(target=perform,args=(body,)).start()
                return self.send(dict(state),status=202)
    class Loop(ThreadingHTTPServer):
        def service_actions(self):
            if state.get('status')!='running' and time.monotonic()-last[0]>1800:
                threading.Thread(target=self.shutdown,daemon=True).start()
    with Loop(('127.0.0.1',0),Handler) as srv:
        host='127.0.0.1:'+str(srv.server_port)
        origin='http://'+host
        link=origin+prefix
        print(link,flush=True)
        if openpage:
            import webbrowser
            webbrowser.open(link)
        srv.serve_forever(poll_interval=.5)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest='mode')
    gui=modes.add_parser('gui',help='Open the local browser workstation')
    gui.add_argument('--no-browser',action='store_true')
    run=modes.add_parser('run',help='Compute and save a JSON case')
    run.add_argument('config',nargs='?',type=Path,default=base/'examples/demo.json')
    args=cli.parse_args()
    if args.mode=='run':
        import basis
        cfg=json.loads(args.config.read_text('utf-8-sig'))
        target=basis.persist(cfg,print)
        record=json.loads((target/'result.json').read_text('utf-8'))
        print(json.dumps(dict(estimates=record['estimates'],threshold=record['threshold'])))
        print(target)
    else:
        serve(not getattr(args,'no_browser',False))

if __name__=='__main__':
    main()
