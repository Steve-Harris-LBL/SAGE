"""Asus-only calibration followed by gated production fleets in fresh processes: second run of the 6,100 kWh / total-loss-charge
campaign, after the first calibration cycled (PLAN_AMENDMENT_1.md).

This is run_campaign.py of this folder with three things changed and nothing else: the output folder (asus_run2, so the first
attempt in asus/ stays as it was), the calibration driver (calibrate_bracketed.calibrate_bracketed, which is the plain iteration
until a cycle and bisection after it), and one more gate before the fleets (the known-answer control of that driver must have
held). Process creation, stream handling, the other gates and the order of stages are unchanged.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import run_revision as rr
from calibrate_bracketed import calibrate_bracketed
from hold_recorder import HoldRecorder
from objective_recorder import ObjectiveRecorder
HERE=Path(__file__).resolve().parent
OUT=HERE/'asus_run2'
RELEASE=HERE/'release'
CLEARANCE=HERE/'RUN_CLEARANCE_RUN2.json'
CONTROL=HERE/'verification'/'CONTROL_DRIVER.json'
RULING="Steve 2026-09-29, Asus chat: authorizes 6.1 MWh and charging each candidate's total predicted degradation loss; implement and verify both changes, recalibrate, then run baseline, price-only and two-hour fleets; retain 25 C, 80% retirement, the 25-year horizon and paired inputs; preserve previous runs."
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
class Recorder(HoldRecorder):
 """Both recorders observe only: each calls the wrapped function unchanged and returns its result unchanged."""
 def __init__(self):
  super().__init__();self.objective=ObjectiveRecorder()
 def install(self,ns):
  super().install(ns);self.objective.install(ns);return self
 def write(self,path):
  super().write(path);self.objective.write(Path(path).with_name('objective_selection.json'))
def verify():
 rr.verify_baseline(RELEASE)
 gate=json.loads(CLEARANCE.read_text(encoding='utf8'))
 if not gate['cleared']:raise RuntimeError('Release not cleared')
 for name,digest in gate['sha256'].items():
  if sha(HERE/name)!=digest:raise RuntimeError('Clearance file changed: '+name)
 return gate
def require_driver_control():
 if not CONTROL.exists():raise RuntimeError('The known-answer control of the calibration driver has not reported; no fleet may start')
 c=json.loads(CONTROL.read_text(encoding='utf8'))
 if c.get('held') is not True:raise RuntimeError('The known-answer control of the calibration driver did not hold; no fleet may start')
 return c
def calibrate():
 out=OUT/'calibration'
 if out.exists():raise FileExistsError('Existing calibration output: inspect it rather than duplicate or overwrite')
 rec=Recorder()
 calibrate_bracketed(RELEASE,out,3e-4,20,rec,RULING)
 rec.write(out/'hold_incidence.json')
 report=json.loads((out/'calibration.json').read_text())
 last=report['iterations'][-1]
 if not report['converged'] or last['reference_right_censored']:
  raise RuntimeError('New reference did not meet launch gate; preserve evidence and review before fleets')
 if last.get('breakin_fade',0)!=0:
  raise RuntimeError('P-6100-2 failed in calibration; review before fleets')
 schedule=json.loads((out/f"iteration_{last['iteration']:02d}_schedule.json").read_text())
 if not any(r['reference_bounded_at_retirement'] for r in schedule):
  raise RuntimeError('Reference retirement hold was not exercised over full horizon')
 if any(r['reference_soh_for_physics']<.8 for r in schedule):
  raise RuntimeError('Planning physical SOH fell below retirement floor')
 rr.verify_baseline(out/'calibrated_baseline')
 control=require_driver_control()
 groups=rec.objective.report()['groups']
 final=groups[-1] if groups else {}
 dump(out/'LAUNCH_GATE.json',{'pass':True,'reference_retired':True,'reference_hold_exercised':True,
  'source_clearance_sha256':sha(CLEARANCE),'calibration_report_sha256':sha(out/'calibration.json'),
  'elapsed_reference_hours':last['elapsed_simulated_hours'],'definition':report['definition'],'solver':report['solver'],'accepted_by':report['accepted_by'],
  'driver_control':{'held':control['held'],'sha256':sha(CONTROL)},
  'objective_recorder_final_iterate':{k:final.get(k) for k in ['price','days','days_with_feasible_candidates','days_selection_differs','max_cycle_spread_usd','min_gap_best_to_second_usd','rows_missing_new_keys']}})
def fleet(scenario):
 c=OUT/'calibration'
 gate=json.loads((c/'LAUNCH_GATE.json').read_text())
 if not gate['pass'] or sha(c/'calibration.json')!=gate['calibration_report_sha256']:
  raise RuntimeError('Calibration launch gate changed')
 require_driver_control()
 rr.fleet(c/'calibrated_baseline',OUT/('fleet_'+scenario),scenario,None,False)
def child(stage,scenario=None):
 tag=stage if scenario is None else 'fleet_'+scenario
 args=[sys.executable,'-u',str(Path(__file__)), '--stage',stage]
 if scenario:args+=['--scenario',scenario]
 with (OUT/(tag+'.log')).open('x',encoding='utf8') as log:
  p=subprocess.Popen(args,cwd=str(HERE),stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'})
  dump(OUT/(tag+'_launch.json'),{'machine':platform.node(),'pid':p.pid,'started':time.strftime('%Y-%m-%d %H:%M:%S'),'args':args,'clearance_sha256':sha(CLEARANCE)})
  code=p.wait()
  if code:raise RuntimeError(tag+' failed with exit code '+str(code))
 return tag
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','calibrate','fleets','fleet'],required=True)
 ap.add_argument('--scenario',choices=['baseline','price','two_hour']);ap.add_argument('--fleet-workers',type=int,choices=[1,2,3],default=2)
 a=ap.parse_args()
 if platform.node().upper()!='STEVE_ASUS':raise RuntimeError('Full campaign belongs to STEVE_ASUS')
 verify();OUT.mkdir(exist_ok=True)
 if a.stage=='calibrate':calibrate();return
 if a.stage=='fleet':
  if not a.scenario:raise ValueError('Specify scenario')
  fleet(a.scenario);return
 with (OUT/('pipeline_claim.json' if a.stage=='all' else 'fleets_claim.json')).open('x',encoding='utf8') as f:
  json.dump({'machine':platform.node(),'pid':os.getpid(),'started':time.strftime('%Y-%m-%d %H:%M:%S'),'stage':a.stage,'fleet_workers':a.fleet_workers,'clearance_sha256':sha(CLEARANCE)},f,indent=2)
 if a.stage=='all':child('calibrate')
 with ThreadPoolExecutor(max_workers=a.fleet_workers) as pool:
  futures=[pool.submit(child,'fleet',s) for s in ['baseline','price','two_hour']]
  for f in as_completed(futures):print(f.result()+' completed',flush=True)
 dump(OUT/'pipeline_completion.json',{'complete':True,'machine':platform.node(),'finished':time.strftime('%Y-%m-%d %H:%M:%S'),'arms':['baseline','price','two_hour']})
if __name__=='__main__':main()
