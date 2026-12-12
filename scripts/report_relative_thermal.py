"""Publish numeric validation aggregates; never publish images or reason strings."""
import json,hashlib
from pathlib import Path
import numpy as np


def main():
    root=Path('D:/aicup-solar/runs/wp10/thermal')
    evidence={'implementation_sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in [
        'src/aicup_solar/relative_thermal.py','src/aicup_solar/thermal_contrast.py','scripts/validate_relative_thermal.py']},'validation_sha256':{}}; lines=['# WP10 C：同影像相對熱度實測','',
        '每格 AP / AUC / R90；來源列為四個來源等權 macro，匿名70/30為代理，並非時間。所有影像變換僅用訓練集。','',
        '|假說|色盤|方法|來源 macro|匿名代理|','|---|---|---|---|---|']
    detail=['','## 各來源與融合權重','',
        '|假說|色盤|留出來源|權重|規則 AP/AUC/R90|融合 AP/AUC/R90|',
        '|---|---|---|---:|---|---|']
    def vector(metric):
        return [metric[k] for k in ['ap','auc','recall_at_precision90']]
    def fmt(values):return '/'.join(f'{v:.6f}' for v in values)
    for hypothesis in ['bright','contrast','contrast-mean']:
        suffix='' if hypothesis=='bright' else '-'+hypothesis
        path=root/f'wp9-base-v1{suffix}-validation.json'
        data=json.loads(path.read_text());evidence['validation_sha256'][hypothesis]=hashlib.sha256(path.read_bytes()).hexdigest()
        evidence[hypothesis]=dict(aggregates={},source_rows=[])
        for mode in ['gray','hot','inferno']:
            source=[r for r in data['rows'] if r['validation']=='source' and r['mode']==mode]
            proxy=next(r for r in data['rows'] if r['validation']=='anonymous70' and r['mode']==mode)
            evidence[hypothesis]['aggregates'][mode]={}
            for method in ['classifier','rule','fusion']:
                macro=np.mean([vector(r['metrics'][method]) for r in source],axis=0).tolist()
                other=vector(proxy['metrics'][method])
                evidence[hypothesis]['aggregates'][mode][method]=dict(source_macro=macro,anonymous_proxy=other)
                lines.append(f'|{hypothesis}|{mode}|{method}|{fmt(macro)}|{fmt(other)}|')
            for r in source:
                detail.append(f"|{hypothesis}|{mode}|{r['case']}|{r['weight']}|{fmt(vector(r['metrics']['rule']))}|{fmt(vector(r['metrics']['fusion']))}|")
                evidence[hypothesis]['source_rows'].append({k:r[k] for k in ['case','mode','weight','modules','valid_modules','usable_modules','metrics']})
    Path('collaboration/evidence/wp10-thermal.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    Path('collaboration/reports/WP10_THERMAL_RESULTS.md').write_text('\n'.join(lines+detail)+'\n',encoding='utf-8')


if __name__=='__main__':main()
