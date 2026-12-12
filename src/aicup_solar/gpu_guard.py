"""Read-only Windows/Linux GPU compute guard; never terminate processes."""
import os,re,subprocess


def compute_pids(table):
    """The WDDM compute-apps query also lists desktop C+G, so use typed rows.

    CUDA-only C rows are blocked. C+G rows are cross-checked for Python/WSL/
    Ollama runtimes; ordinary desktop rendering is intentionally preserved.
    """
    output=[]
    for line in table.splitlines():
        match=re.search(r'\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.+?)\s+\|',line)
        if match:
            pid,kind,name=match.groups()
            if kind=='C' or (kind=='C+G' and re.search(r'python|wsl|vmmem|llama|ollama',name,re.I)):output.append(int(pid))
    return output


def require_idle(min_free_mib=12000):
    table=subprocess.check_output(['nvidia-smi'],text=True)
    other=[pid for pid in compute_pids(table) if pid!=os.getpid()]
    if other:raise RuntimeError(f'GPU training/compute PID(s) {other}; no process stopped')
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<min_free_mib:raise RuntimeError(f'GPU occupied ({free} MiB free); no process stopped')
    return dict(free_mib=free,table=table)
