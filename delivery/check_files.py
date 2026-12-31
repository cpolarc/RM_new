"""Run python check_files.py to verify all shipped files without third-party libraries."""
from pathlib import Path
import hashlib
def main():
    root=Path(__file__).resolve().parent
    listed=set()
    for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        expected,name=line.split('  ',1)
        src=root/name
        if (name in listed or Path(name).is_absolute() or '..' in Path(name).parts
                or not src.is_file() or root not in src.resolve().parents):
            raise ValueError(name)
        with src.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError(name)
        listed.add(name)
    if not listed:raise ValueError('empty manifest')
    print('SHA-256 OK',len(listed),'files')
if __name__=='__main__':main()
