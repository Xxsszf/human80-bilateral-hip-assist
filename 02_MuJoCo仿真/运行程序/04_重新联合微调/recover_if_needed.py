from pathlib import Path
import psutil,subprocess,sys,time
p=Path(__file__).resolve().parent
pid=int((p/'integrate.pid').read_text(encoding='utf-8-sig'))
while psutil.pid_exists(pid):
    if (p/'final/completed.json').exists():sys.exit(0)
    time.sleep(4)
if not (p/'final/completed.json').exists():
    sys.exit(subprocess.run([sys.executable,'-B','-u','-X','utf8',str(p/'resume_final.py')],cwd=p).returncode)
