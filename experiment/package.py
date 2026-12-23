"""Package the experiment without any real images, neighbors, or real feature vectors."""
from pathlib import Path
import hashlib, zipfile

def collect():
    for pattern in ('*.py','*.md','requirements.txt','experiment/*.py','original/*',
                    'data/*.txt','data/*.json','data/prepare.log','runs/*.csv',
                    'runs/*.json','runs/*.log','runs/*.txt','runs/all_fixed.png',
                    'runs/features/kid*.csv','runs/nearest_local/matches.csv'):
        for path in sorted(Path('.').glob(pattern)):
            if path.is_file() and path.name!='headers.txt': yield path
    for label in 'ABCDER':
        for path in sorted((Path('runs')/label).rglob('*')):
            if path.is_file() and path.suffix in ('.pt','.json','.npy','.npz','.txt','.png','.csv'):
                yield path

def main():
    dest=Path('CelebA32_results.zip')
    with zipfile.ZipFile(dest,mode='x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in collect(): z.write(p,p.as_posix())
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(not k.endswith(('.jpg','local_crop_check.png')) for k in z.namelist())
        print(dest,len(z.namelist()),dest.stat().st_size)
    with dest.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    dest.with_suffix('.sha256').write_text(f'{digest}  {dest.name}\n')
    print(digest)

if __name__=='__main__': main()
