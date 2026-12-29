"""Bundle only runtime assets plus the lane coordinates. Check relocated layers."""
import os
import subprocess
import sys
import tempfile
import zipfile
from common import OUT,USD,ROOT

dest = OUT/'Astra-Isaac.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for path in sorted(USD.rglob('*')):
        if path.is_file() and path.suffix in {'.usda','.usdc','.png','.jpg'}:
            z.write(path,path.relative_to(OUT))
    for file in ['drive.json','drive.png']:
        path = OUT/'reports'/file
        if path.exists():
            z.write(path,path.relative_to(OUT))
with tempfile.TemporaryDirectory(dir=OUT) as tmp:
    with zipfile.ZipFile(dest) as z:
        z.extractall(tmp)
    subprocess.run([sys.executable,str(ROOT/'scripts/validate.py')],check=True,
                   env={**os.environ,'ASTRA_OUT':tmp})
print(dest.name,dest.stat().st_size)
