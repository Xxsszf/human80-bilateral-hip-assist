from pathlib import Path
import subprocess,sys,time,json,psutil
from datetime import datetime
from comparison_doc import render
ROOT=Path(__file__).resolve().parent
deadline=datetime(2027,1,1,18).timestamp()
def main():
    while time.time()<deadline:
        try:
            render()
            status=json.loads((ROOT/'queue_status.json').read_text(encoding='utf8'))
            if status['phase'].startswith(('all tests complete','tests complete','incomplete','error','stopped')):break
            if (ROOT/'STOP.request').exists():break
        except Exception as exc:print('Report pending',exc,flush=True)
        time.sleep(45)
    render()
if __name__=='__main__':main()
