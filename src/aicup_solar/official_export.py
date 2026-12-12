"""Our implementation of the published wire contract; never embeds author code."""
import json,os,subprocess,sys
from dataclasses import replace
from pathlib import Path
from .official_data import LABELS,polygon,test_keys
from .schema import Instance


class OfficialExporter:
    name='official-path-key-json-v1'
    def __init__(self,kit):self.kit=Path(kit);self.keys=test_keys(kit)
    def project(self,predictions):
        return [replace(s,instances=[replace(i,confidence=None,text=i.text if i.label!='solar_panel' else None) for i in s.instances]) for s in predictions]
    def export(self,predictions,path):
        if {s.sample_id for s in predictions}!=set(self.keys) or len(predictions)!=len(self.keys):raise ValueError('Require exactly every test key')
        by_id={s.sample_id:s for s in predictions};output={};total=0
        for key in self.keys:
            instances=by_id[key].instances
            if len(instances)>500:raise ValueError('Per-image object limit exceeded')
            total+=len(instances);objects=[]
            for i in instances:
                if i.label not in LABELS or i.polygon.geom_type!='Polygon' or i.polygon.interiors:
                    raise ValueError('Official exporter requires a simple Polygon without holes')
                points=[[float(x),float(y)] for x,y in list(i.polygon.exterior.coords)[:-1]]
                if not 2<=len(points)<=100 or any(abs(v)>1e6 for p in points for v in p):raise ValueError('Invalid official points')
                obj=dict(label=i.label,points=points)
                if i.label!='solar_panel':
                    if i.text is not None and (not isinstance(i.text,str) or len(i.text)>500):raise ValueError('Invalid official reason')
                    obj['reason']=i.text
                objects.append(obj)
            output[key]=objects
        if total>400000:raise ValueError('Total object limit exceeded')
        path.write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
        if path.stat().st_size>52428800:raise ValueError('Official byte limit exceeded')
        env=os.environ|{'PYTHONUTF8':'1'}
        # -I ignores PYTHONUTF8, so also use the equivalent explicit -X utf8.
        result=subprocess.run([sys.executable,'-I','-X','utf8',str(self.kit/'make_submission.py'),'--check',str(path),
            '--test-images',str(self.kit/'test_images.csv')],env=env,capture_output=True,encoding='utf-8')
        if result.returncode:raise RuntimeError(f'Official checker exit {result.returncode}: {result.stdout}\n{result.stderr}')
        self.last_check=dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    def read(self,path,references):
        payload=json.loads(path.read_text(encoding='utf-8'));result=[]
        if set(payload)!=set(self.keys):raise ValueError('Official roundtrip key mismatch')
        for s in references:
            instances=[Instance(polygon(o['points']),o['label'],o.get('reason') if o['label']!='solar_panel' else None) for o in payload[s.sample_id]]
            result.append(replace(s,instances=instances))
        return result
