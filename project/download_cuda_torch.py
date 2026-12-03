"""Fetch a pinned official wheel in checked byte ranges, then verify its SHA-256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import requests

URL='https://download.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp312-cp312-win_amd64.whl'
SIZE=2510680879
SHA='3c3f705fb125edbd77f9579fa11a138c56af8968a10fc95834cdd9fdf4f1f1a6'
ROOT=Path(__file__).resolve().parent/'.local_downloads'
PARTS=ROOT/'torch-parts'
PARTS.mkdir(parents=True,exist_ok=True)
CHUNK=16*1024*1024


def fetch(start):
    end=min(SIZE,start+CHUNK)-1
    path=PARTS/f'{start}.part'
    if path.exists() and path.stat().st_size==end-start+1:
        return path
    for attempt in range(4):
        try:
            with requests.get(URL+f'?range_start={start}',headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(20,50)) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{SIZE}'
                content=r.content
                assert len(content)==end-start+1,(start,len(content))
                path.write_bytes(content)
                return path
        except Exception:
            if attempt==3:raise
            time.sleep(attempt+1)


starts=list(range(0,SIZE,CHUNK))
with ThreadPoolExecutor(max_workers=6) as pool:
    futures=[pool.submit(fetch,start) for start in starts]
    for count,future in enumerate(as_completed(futures),1):
        future.result()
        if count%20==0 or count==len(starts):
            print(f'Checked download segments: {count}/{len(starts)}',flush=True)
wheel=ROOT/'torch-2.5.1+cu124-cp312-cp312-win_amd64.whl'
digest=hashlib.sha256()
with wheel.open('wb') as target:
    for start in starts:
        with (PARTS/f'{start}.part').open('rb') as source:
            while chunk:=source.read(1024*1024):
                digest.update(chunk);target.write(chunk)
assert wheel.stat().st_size==SIZE
assert digest.hexdigest()==SHA,(digest.hexdigest(),SHA)
print('Official CUDA wheel SHA-256 verified.',flush=True)
