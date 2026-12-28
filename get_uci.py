import concurrent.futures, hashlib, urllib.request, zipfile, time, json
from pathlib import Path
files={447:'condition+monitoring+of+hydraulic+systems',849:'power+consumption+of+tetouan+city',374:'appliances+energy+prediction',322:'gas+sensor+array+under+dynamic+gas+mixtures'}
root=Path('inputs/uci')
def get(k):
    p=root/f'{k}.zip'
    tmp=p.with_suffix('.tmp')
    url=f'https://archive.ics.uci.edu/static/public/{k}/{files[k]}.zip'
    for n in range(3):
        try:
            if not p.exists():
                with urllib.request.urlopen(url,timeout=120) as r,tmp.open('wb') as f:
                    while b:=r.read(1048576): f.write(b)
                with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
                tmp.replace(p)
            with open(p,'rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
            if k==447: assert sha=='24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'
            lock=Path(__file__).with_name("uci_sha256.json")
            if lock.exists() and sha!=json.loads(lock.read_text())[str(k)]: raise ValueError('Unexpected UCI revision')
            print(k,sha,zipfile.ZipFile(p).namelist()[:3],flush=True)
            return sha
        except Exception as e:
            print(k,str(e)[:64],flush=True)
            time.sleep(3+n*5)
    raise RuntimeError(k)
if __name__=="__main__":
    root.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        sums=dict(zip(files,pool.map(get,files)))
    (root/'sha256.json').write_text(json.dumps(sums,indent=2))
