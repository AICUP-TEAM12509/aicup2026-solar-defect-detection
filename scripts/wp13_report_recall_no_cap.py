"""Publish aggregate evidence for the revised, uncapped WP13 experiment."""
import argparse,hashlib,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
TASK='linick-wp13-ir-blob-recall'
EXP='linick-20261117-wp13-recall-no-cap'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def num(value):return '—' if value is None else f'{value:.6f}'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--job-id',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    s=json.loads((a.out/'summary.json').read_text());identity=s['identity']
    match=re.search(r'(\d+) passed, (\d+) deselected.*?in ([0-9.]+)s',(a.out/'pytest.log').read_text(encoding='utf-8'))
    if not match:raise ValueError('Passing full pytest log required')
    tests=dict(passed=int(match[1]),deselected=int(match[2]),seconds=float(match[3]),cpu_only=True)
    stem=TASK+'--'+EXP
    report=Path('collaboration/reports')/(stem+'.md');evidence=Path('collaboration/evidence')/(stem+'.json');result=Path('collaboration/results')/(EXP+'.json')
    old=Path('collaboration/evidence/linick-wp13-ir-blob-recall--linick-20261117-wp13-ir-blob-recall.json')
    previous=json.loads((REPO/old).read_text())
    if previous['validation']!={k:identity[k] for k in ['dataset_version','split_sha256','evaluator_version']}:raise ValueError('Prior diagnosis validation differs')
    public=dict(s);public['tests']=tests;public['source_report_sha256']=sha(__file__)
    public['prior_diagnosis']=dict(source=str(old).replace('\\','/'),sha256=sha(REPO/old),counts=previous['diagnosis'],qualifiers=previous['diagnostic_qualifiers'])
    # These are aggregates only; no sample IDs, geometries, pixels, labels or reason strings.
    write(REPO/evidence,public)
    lines=['# WP13 修訂：移除每圖上限，優先召回', '',
        f'Task `{TASK}`；experiment `{EXP}`；owner linick；CPU-only。', '',
        '結論：已依協調者最新指令，完全取消cap與second_z選參，以無cap z≥8為基準。新策略未提高召回，不產生候選，不改主線。', '',
        '協調者於de11fbd記錄cap候選Public總分.6017、hotspot .153，要求停用cap；這是協調紀錄，非本輪自行查證排行榜。本輪沒有再上傳或看測試影像。', '',
        '## A：診斷、選參與召回', '',
        '先前同資料版本的漏報診斷保留：G04共85例，邊界0／重複0／大範圍16／噪音敏感35／其他34；G03共21例，0／5／0／4／12。這是反事實救回能力的互斥歸因，並非人工因果真值。G04噪音敏感35例全部同圖只有1個GT熱斑，不能稱為多熱斑撐高MAD。來源SHA記於evidence，沒有把舊診斷冒充新執行。', '',
        '新實驗在執行前以commit固定規格：最多三類改動（邊界0/1格；31核加整模組熱度z；去掉最高1/2峰的噪音估計），並搜尋z=3/4/5/6/7/8/10/12。只在其餘來源選參，依recall、F1、precision依序排序。',
        '「precision不明顯變差」採保守的相對95%下限，套用整體及有異常訓練群組；純正常群組FP仍限原版1.2倍；保留G02 F1不下降。這些是操作上的事前假設，不是官方規則。沒有再限制有異常群組的FP增幅20%。',
        '不足6模組的fallback在每個外折只用訓練來源重擬合；歷史固定16.2/6.5只作原版對照，沒有作為候選選入。另列crossfit_z8作同校準協議對照。', '',
        '|方法|TP|FP|FN|precision|recall|計數F1|','|---|---:|---:|---:|---:|---:|---:|']
    for name,m in s['results']['gray'].items():
        v=m['all'];lines.append(f"|{name}|{v['tp']}|{v['fp']}|{v['fn']}|{num(v['precision'])}|{num(v['recall'])}|{num(v['f1'])}|")
    lines+=['', '全部12個留出折均選回base z8，故沒有新召回收益；不是選回cap。crossfit與歷史原版的微小差異來自fallback校準，GT多1個FP在G10。', '',
        '|留出群組|TP|FP|FN|precision|recall|F1|','|---|---:|---:|---:|---:|---:|---:|']
    for g,v in s['results']['gray']['improved']['groups'].items():lines.append(f"|{g}|{v['tp']}|{v['fp']}|{v['fn']}|{num(v['precision'])}|{num(v['recall'])}|{num(v['f1'])}|")
    lines+=['', '—為分母0；無GT群組不填假recall。低門檻與三類變體已在內層搜尋，但沒有符合保護條件且訓練recall更高的選擇。特別是G02在z8已達recall=1，額外誤報會使其F1下降；G03僅10TP/1FP，單一額外FP就會明顯改變precision，因此目前群組保護條件相當嚴格。未在看過外折結果後放寬並重選。', '',
        '|模式|原版F1|新策略precision|新策略recall|新策略F1|','|---|---:|---:|---:|---:|']
    for mode,d in s['results'].items():
        v=d['improved']['all'];lines.append(f"|{mode}|{num(d['original']['all']['f1'])}|{num(v['precision'])}|{num(v['recall'])}|{num(v['f1'])}|")
    lines+=['', 'INFERNO/MAGMA/HOT由訓練灰階圖產生，前景之外先填黑，JPEG品質90編解碼後不再填黑；使用灰階選好的同一policy，不依色盤重調。新策略HOT比灰階F1下降.050910，略超.05；更重要的是灰階recall完全未增。', '',
        '|事前採用條件|通過|','|---|---|']
    lines += [f'|{k}|{v}|' for k,v in s['gates'].items()]
    lines+=['', 'F1需比無cap原版提升.02（即至少.680156），recall需增加；不再以.757為基準。precision群組保護通過，其餘三項未通過。', '',
        '## B：OOF官方soft-IoU', '',
        f"既有1046張IR、{s['oof_modules']}個預測多邊形，重新讀圖提特徵並用repo官方定位規則計算hotspot；未使用GPU。舊cap數字只在前輪報告保留為歷史對照，不作本輪基準。", '',
        '|方法|預測數|soft precision|soft recall|hotspot F1|','|---|---:|---:|---:|---:|']
    if s['soft_iou']:
        for name,m in s['soft_iou'].items():
            v=m['all'];lines.append(f"|{name}|{v['pred']}|{num(v['precision'])}|{num(v['recall'])}|{num(v['f1'])}|")
        lines+=['', '|群組|原版F1|新策略F1|新策略soft recall|','|---|---:|---:|---:|']
        for g,v in s['soft_iou']['improved']['groups'].items():lines.append(f"|{g}|{num(s['soft_iou']['original']['groups'][g]['f1'])}|{num(v['f1'])}|{num(v['recall'])}|")
    lines+=['', 'OOF重新校準多出3個FP（G10），沒有增加soft recall。既有OOF缺完整訓練commit與權重manifest；已固定artifact SHA與覆蓋，不宣稱獨立重現舊模型隔離。只評hotspot，非三類總分或文字分數。', '',
        '## C：不產生候選', '',
        '未達召回與F1改進條件，因此沒有讀測試影像、重算測試分數、reassemble、產生或上傳新提交。若後續通過，候選必須以cand-wp12-blob8（無cap、無eo_speckle）為基礎，不沿用cap候選。既有檔案留存供追溯，沒有改動。', '',
        '## 驗證、版本與交接', '',
        f"完整CPU pytest：{tests['passed']} passed、{tests['deselected']} deselected，{tests['seconds']:.2f}秒；blob測試6項通過。首次新增測試捕捉到零預測precision=None時的排序TypeError，已在正式實驗前修正，未留下失敗實驗當成功。", '',
        f"數值執行耗時{s['seconds']:.2f}秒，code commit `{identity['code_commit']}`，spec SHA `{identity['spec_sha256']}`。實際local job `{a.job_id}`，direct CPU，compute.validate_spec通過；沒有mock/gateway或遠端執行證明。", '',
        '資料／split／evaluator／原圖像素／依賴雜湊見evidence。預先存在WP11檔案不改不刪，其未提交依賴另以SHA標示；code commit本身不包含這些既有修改。私有產物只在本機，尚未透過私有管道交換。', '',
        '可延續的教訓：每圖異常數量先驗不保證跨域成立，不得把訓練cap收益當測試部署依據；未通過來源留出與召回門檻就不產生候選。', '',
        '## 待確認', '',
        '本輪保守採每個異常來源precision保留95%並保留G02 F1不下降，會限制低門檻增加召回；若協調者希望只保護整體precision，應另開事前固定規格，不能把本輪外折結果拿來重調後仍宣稱無偏。既有OOF來源完整性仍待補。', '',
        '```powershell',
        'conda run -n aicup-solar python -I scripts/wp13_recall_no_cap.py pin --root <artifact-root> --out <new-output>',
        'conda run -n aicup-solar python -I scripts/wp13_recall_no_cap.py run --root <artifact-root> --out <new-output> --workers 4',
        'python -I scripts/collaboration.py validate','```','']
    (REPO/report).write_text('\n'.join(lines),encoding='utf-8')
    artifacts=[dict(uri='linick-store:wp13-recall/'+name,sha256=sha(a.out/name)) for name in ['summary.json','policy.json','training-search.json','deployment-policy.json','pytest.log','run.log']]
    metrics={f"{name}_{field}":v['all'][field] for name,v in s['results']['gray'].items() for field in ['precision','recall','f1']}
    metrics.update(original_soft_f1=s['soft_iou']['original']['all']['f1'],revised_soft_f1=s['soft_iou']['improved']['all']['f1'],acceptance_passed=int(s['accepted']),pytest_passed=tests['passed'])
    write(REPO/result,dict(protocol_version=1,experiment_id=EXP,task_id=TASK,participant_id='linick',resource_alias='linick-cpu',job_id=a.job_id,status='succeeded',code_commit=identity['code_commit'],spec_sha256=identity['spec_sha256'],**{k:identity[k] for k in ['dataset_version','split_sha256','evaluator_version']},hardware=s['hardware'],metrics=metrics,duration_seconds=s['seconds'],artifacts=artifacts,limitations=['Successful CPU measurement, not accepted improvement or leaderboard result.','No cap; coordinator supersedes original WP13 cap protocol.','Per-source precision retention and G02 F1 guard are conservative predeclared interpretations.','OOF producer training provenance incomplete; private artifacts local only.','Protected pre-existing dirty WP11 dependencies separately hashed; not contained in code_commit.','Direct local CPU authorization; spec validated, not mock or deployed gateway.']))
    taskpath=REPO/'collaboration/tasks'/(TASK+'.json');task=json.loads(taskpath.read_text());task.update(status='review',revision=task['revision']+1,updated_at=datetime.now(timezone.utc).isoformat())
    if EXP not in task['experiments']:task['experiments'].append(EXP)
    task['handoff']=dict(summary='Revised uncapped recall-first LOGO complete. Original count F1/recall .660156/.761261; revised .659512/.761261; official OOF soft F1 .662681 -> .660664. All folds choose base z8. No candidate.',next_action='Keep uncapped z8 original. Never apply per-image cap. Review conservative source-precision/G02 guards before any separately predeclared follow-up. No GPU or upload.',blockers=[],evidence=[str(path).replace('\\','/') for path in [report,evidence,result]]+['tests/test_blob_recall.py'])
    write(taskpath,task);print(json.dumps(dict(report=str(report),accepted=s['accepted'],tests=tests)))


if __name__=='__main__':main()
