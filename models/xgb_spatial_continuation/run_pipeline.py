"""Single controller: train within fixed budget, then independently audit."""
from pathlib import Path
import json,subprocess,sys,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
try:
    for script,logname in [('run_campaign.py','execution.log'),('audit_completion.py','post_run_audit.log')]:
        with (HERE/logname).open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('CAMPAIGN_PIPELINE_AND_INDEPENDENT_AUDIT_COMPLETE',flush=True)
except Exception:
    (HERE/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),successful_fits_preserved=True),indent=2)+'\n',encoding='utf-8');raise
