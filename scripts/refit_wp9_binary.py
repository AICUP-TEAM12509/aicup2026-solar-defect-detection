"""Refit the explicitly exploratory worst-regime WP9 binary candidates."""
import os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    if not sys.flags.isolated:raise SystemExit('Use python -I')
    from run_anomaly_screen import freeze_code
    output=Path('D:/aicup-solar/runs/wp9');frozen,digest=freeze_code(output/'refit-code-v1')
    for modality,recipe in [('EO','swap'),('IR','relative')]:
        subprocess.run([sys.executable,'-I',str(frozen/'scripts/anomaly_validate.py'),'run','--modality',modality,'--output',str(output),
            '--recipe',recipe,'--tag',f'wp9-final-{recipe}-v1','--validation','final','--epochs','12','--iters','300','--batch','64'],
            check=True,env=os.environ|{'AICUP_CODE_SNAPSHOT':digest})


if __name__=='__main__':main()
