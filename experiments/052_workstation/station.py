"""Local case storage, result validation and execution."""
from pathlib import Path
import base64,sys,re,json,hashlib,traceback
D=Path(__file__).resolve().parent
HOME=Path.home()/'xray_overlay'/'talbot-overlay'/'cases'
def inventory():
    return [p.name for p in sorted(HOME.glob('*'),reverse=True)
        if re.fullmatch(r'\d{8}_\d{6}_\d{6}',p.name) and p.resolve().parent==HOME.resolve()
        and (p/'result.json').is_file() and not (p/'result.json').is_symlink()]
def page():
    return (D/'station.html').read_bytes()
def get(handler,r):
    send=handler.send
    if r=='lab/list':return send(inventory())
    bits=r.split('/')
    if len(bits)!=3 or bits[2] not in inventory() or bits[1] not in ('data','scan','config'):
        return send({},status=404)
    _,action,key=bits
    d=HOME/key
    try:
        meta=json.loads((d/'result.json').read_text('utf8'))
        if action=='config':
            return send(meta['settings'],extra=('Content-Disposition',f'attachment; filename="{key}.json"'))
        file=d/'scan.npz'
        if file.resolve()!=d.resolve()/'scan.npz':raise ValueError
        data=file.read_bytes()
        if hashlib.sha256(data).hexdigest()!=meta['sha256']:raise ValueError
        if action=='scan':
            return send(data,'application/octet-stream',extra=('Content-Disposition',f'attachment; filename="{key}.npz"'))
        import io,numpy as np
        with np.load(io.BytesIO(data),allow_pickle=False) as arr:
            result=json.loads(str(arr['meta']))
            result['views']={k:base64.b64encode(arr[k].astype('<f4').tobytes()).decode('ascii')
                for k in ('counts','expected','reference','air','contrasts')}
            result['null']=arr['null'].tolist()
            return send(result)
    except (OSError,ValueError,KeyError,TypeError):
        return send(dict(message='算例不完整或内容校验失败'),status=409)
def run(body,notify):
    try:
        if str(D) not in sys.path:sys.path.insert(0,str(D))
        import basis
        return dict(status='complete',kind='lab',case=basis.persist(body,notify).name)
    except Exception as e:
        traceback.print_exc()
        return dict(status='failed',kind='lab',message=str(e) if isinstance(e,ValueError)
            else '计算未完成，请检查终端中的错误。')
