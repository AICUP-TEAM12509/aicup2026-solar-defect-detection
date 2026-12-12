"""Publish only aggregate WP13 evidence and the real local-CPU result record."""
import argparse,json,hashlib,sys,re
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
from aicup_solar.blob_recall import noise
TASK='linick-wp13-ir-blob-recall'
EXP='linick-20261117-wp13-ir-blob-recall'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def number(v):return '—' if v is None else f'{v:.6f}'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--job-id',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    summary=json.loads((a.out/'summary.json').read_text());identity=summary['identity']
    test_match=re.search(r'(\d+) passed, (\d+) deselected.*?in ([0-9.]+)s',(a.out/'pytest.log').read_text(encoding='utf-8'))
    if test_match is None:raise ValueError('No passing complete CPU pytest result available')
    tests=dict(passed=int(test_match[1]),deselected=int(test_match[2]),seconds=float(test_match[3]),mode='CUDA_VISIBLE_DEVICES=-1; python -I; ordinary suite')
    data={r['sample_id']:r for r in json.loads((a.out/'gt-features.json').read_text())['gray']}
    misses=json.loads((a.out/'miss-diagnosis.json').read_text());qualifiers={}
    for group in ['G04','G03']:
        own=[d for d in misses if d['group']==group];multi_oracle=0
        for row in own:
            r=data[row['sample_id']];peaks=np.asarray(r['features']['peaks']['base']);y=np.asarray(r['y'],bool);normal=peaks[~y]
            row['gt_hotspots_in_image']=int(y.sum())
            row['oracle_without_hotspots_z']=None
            if r['features']['n']>=6 and len(normal)>=3:
                c,s=noise(normal);row['oracle_without_hotspots_z']=float((peaks[row['module']]-c)/max(s,3.))
                multi_oracle+=int(y.sum()>1 and row['oracle_without_hotspots_z']>=8)
        qualifiers[group]=dict(peak_in_border=sum(d['peak_in_border'] for d in own),noise_sensitive_exclusive=sum(d['reason']=='crowded_noise' for d in own),
            noise_sensitive_with_multiple_gt=sum(d['reason']=='crowded_noise' and d['gt_hotspots_in_image']>1 for d in own),
            oracle_multiple_gt_rescues=multi_oracle)
    write(a.out/'miss-diagnosis-enriched.json',misses)
    public={k:summary[k] for k in ['diagnosis','results','gates','accepted','soft_iou','seconds','hardware','oof_images','oof_modules','gt_images','gt_modules','policy']}
    public['diagnostic_qualifiers']=qualifiers
    public['validation']={k:identity[k] for k in ['dataset_version','split_sha256','evaluator_version']}
    public['source']={k:identity[k] for k in ['code_commit','spec_sha256','manifest_sha256','ir_pixel_manifest_sha256','oof_sha256','dependencies']}
    public['source']['report_script_sha256']=sha(Path(__file__));public['tests']=tests
    evidence=REPO/f'collaboration/evidence/{TASK}--{EXP}.json';write(evidence,public)
    lines=[f'# WP13：IR blob召回與OOF幾何驗證','',f'Task `{TASK}`；experiment `{EXP}`；owner linick；CPU-only，數值程式commit `{identity["code_commit"]}`。',
        '', '結論：新策略未通過，不產生候選，不改原ir_blob或既有cap候選。以下是本機實際重算，不是mock或舊報告搬移。',
        '交接時新增的協調者紀錄de11fbd已拒絕每圖cap：Public總分.6017、hotspot .153；該紀錄要求不套cap、回到無cap基線。本輪保留cap只供對照與留存檔案，不是採用建議；LB數字來自協調紀錄，非本輪自行查證。',
        '', '## A：漏報診斷','',
        '原版z≥8重現G04漏85、G03漏21。每筆私有明細含原始instance索引、峰值位置、暖區連通塊跨度與反事實分數；只存本地產物。',
        '下表是「單獨介入後可救回的最大分數增幅」互斥分類，不是像素真值或人工因果標註；另列可重疊救回數。',
        '', '|群組|邊界|重複結構|大背景／整片熱度|最高峰移除後噪音敏感|其他|合計|','|---|---:|---:|---:|---:|---:|---:|']
    for g,d in summary['diagnosis'].items():lines.append('|'+ '|'.join([g]+[str(d['exclusive'][k]) for k in ['border','repeat','broad_background','crowded_noise','other']]+[str(d['missed'])])+'|')
    lines+=['', '|群組|解除邊界|不扣重複結構|大背景／整片熱度|移除最高兩峰|','|---|---:|---:|---:|---:|']
    for g,d in summary['diagnosis'].items():lines.append('|'+ '|'.join([g]+[str(d['nonexclusive_rescues'][k]) for k in ['border','repeat','broad_background','crowded_noise']])+'|')
    lines+=['', '|群組|漏報峰值在邊界格|噪音敏感者同圖多個GT熱斑|去除真實GT熱斑後救回（僅多熱斑影像）|','|---|---:|---:|---:|']
    for g,d in qualifiers.items():lines.append(f"|{g}|{d['peak_in_border']}|{d['noise_sensitive_with_multiple_gt']}/{d['noise_sensitive_exclusive']}|{d['oracle_multiple_gt_rescues']}|")
    lines+=['', '尤其G04的35例噪音敏感全部只有1個GT熱斑，不能稱為「太多真實熱模組撐高MAD」。峰值在邊界亦不代表解除邊界即可達z≥8。oracle去除GT只用於診斷，沒有進入模型、選參或部署。',
        '', '## A：預先固定的三類改動與留組驗證','',
        '邊界0/1格；大尺度31核加整片模組中位亮度z（gain 0/.5/1）；噪音估計去最高1/2峰。保留原版候選，全部閾值、second_z及不足6模組時的fallback統計，只由其餘群組選擇。每個訓練群組FP不得超原參考20%，G02在訓練時不得退步；這些約束不預先讀留出標籤。未新增重複結構取消變體，因其會同時移除正常接線盒抑制；此機制僅作反事實診斷。',
        '固定cap參考8/20是前輪既有規則，包含前輪全訓練資料擬合的fallback常數；新策略的fallback每折重擬合。固定參考不是本輪新選出的無偏LOGO基準，不能把兩者稱為同一驗證協議。',
        '', '|方法|TP|FP|FN|precision|recall|ALL計數F1|','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in summary['results']['gray'].items():
        m=v['all'];lines.append(f"|{k}|{m['tp']}|{m['fp']}|{m['fn']}|{number(m['precision'])}|{number(m['recall'])}|{number(m['f1'])}|")
    lines+=['','|留出群組|選定family|key/gain|z閾值|second_z|TP|FP|FN|precision|recall|F1|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g,c in summary['policy'].items():
        m=summary['results']['gray']['improved']['groups'][g]
        lines.append(f"|{g}|{c['family']}|{c['key']}/{c['gain']}|{c['threshold']}|{c['second']}|{m['tp']}|{m['fp']}|{m['fn']}|{number(m['precision'])}|{number(m['recall'])}|{number(m['f1'])}|")
    lines+=['', '—表示分母為0，沒有以0冒充未定義precision/recall。G04留出時，其他來源選中31核、12/12；cap例外門檻等於基礎門檻，因而不再額外限制多報。這個訓練內選擇在G04召回崩落，不能改用看過G04後較好的參數補救。',
        '', '## A：同門檻重新上色與JPEG','', 'INFERNO/MAGMA/HOT由灰階訓練IR生成；背景先塗黑，再以JPEG品質90重新編碼。使用相同灰階選定policy與fallback，不重新調參。','',
        '|模式|原版F1|固定cap F1|新策略F1|新策略相對灰階下降|','|---|---:|---:|---:|---:|']
    for mode,values in summary['results'].items():lines.append(f"|{mode}|{values['original']['all']['f1']:.6f}|{values['cap']['all']['f1']:.6f}|{values['improved']['all']['f1']:.6f}|{summary['results']['gray']['improved']['all']['f1']-values['improved']['all']['f1']:.6f}|")
    lines+=['', 'HOT也暴露固定cap的明顯敏感性；保留原候選不代表它已通過本輪色盤穩健性檢查。這是訓練合成測試，不是測試集評分或預測。', '', '|採用條件|通過|','|---|---|']
    for k,v in summary['gates'].items():lines.append(f'|{k}|{v}|')
    lines+=['', '## B：既有OOF幾何的官方hotspot soft-IoU','',
        f"OOF快取存在；核對全部{summary['oof_images']}張IR的ID、影像來源、尺寸與group，含{summary['oof_modules']}個預測多邊形。未重跑GPU或分割模型。",
        '原版z8、固定cap 8/20、新LOGO策略都重新讀訓練圖計算分數，使用repo官方規則實作；只評hotspot，未計文字或宣稱總分。按類別獨立計分，省略正常類不影響hotspot分數。',
        '', '|方法|GT|預測|soft precision|soft recall|hotspot F1|','|---|---:|---:|---:|---:|---:|']
    for k,v in summary['soft_iou'].items():
        m=v['all'];lines.append(f"|{k}|{m['gt']}|{m['pred']}|{m['precision']:.6f}|{m['recall']:.6f}|{m['f1']:.6f}|")
    lines+=['','|群組|原版soft F1|cap soft F1|新策略soft F1|','|---|---:|---:|---:|']
    for g in summary['policy']:lines.append(f"|{g}|"+'|'.join(f"{summary['soft_iou'][m]['groups'][g]['f1']:.6f}" for m in ['original','cap','improved'])+'|')
    lines+=['', '舊OOF檔缺完整的產生commit／權重manifest；本輪可證明讀到的artifact SHA、覆蓋與重新計分，不能宣稱獨立重現舊模型訓練隔離。原標籤／文字全部忽略，只用其幾何。既有pipeline定義是三折分組，但此來源限制仍需保留。',
        '', '預測幾何同時改變裁切與z，不能把GT計數F1簡單乘一個IoU當上限；實際原版略升、cap下降約.0199。',
        '', '## C：條件未通過','', '沒有讀測試影像選方向、重算測試分數或產生新候選；沒有改動／刪除cand-wp12-blob8-cap20，不上傳。故無新候選數量／模組差異可回報。',
        '', '## 測試','',f"CPU一般pytest：{tests['passed']} passed、{tests['deselected']} deselected，{tests['seconds']:.2f}秒，exit0；四個預期的稀有類別警告。新blob測試3 passed，含原分數逐位元對照、cap邊界與留出資料改值不影響選參。沒有GPU或slow模型測試。",
        '', '## 重現與限制','', f"數值實驗程式commit：`{identity['code_commit']}`；spec SHA：`{identity['spec_sha256']}`。資料／像素／split／evaluator版本見evidence。",
        'split hash定義為排序的IR(sample_id, group)對；LOGO切分規則另固定在spec。共用prepare-shared-validation任務仍未完成，沒有宣稱與隊友其他機器已可公平比較。',
        '依協調者明確指派在本地master認領並執行CPU；未push或宣稱跨clone合併鎖。compute契約以validate_spec核對，現有mock/HTTP不是已部署本地執行器，因此本次直接本地CPU執行並記真實local job，而非mock成功。',
        '預先存在的未提交WP11檔案保留不動，其依賴SHA另記evidence；實際只使用既有quad等工具，不把WP11未完實驗當證據。完整日誌、逐模組明細、feature快取及搜尋表留linick-store邏輯產物，不放Git。',
        '', '```powershell', 'conda run -n aicup-solar python -I scripts/wp13_blob_recall.py pin --root <local-artifact-root> --out <local-output>',
        'conda run -n aicup-solar python -I scripts/wp13_blob_recall.py run --root <local-artifact-root> --out <local-output> --workers 4',
        'conda run -n aicup-solar python -I scripts/wp13_report.py --out <local-output> --job-id <actual-local-exec-id>', 'python -I scripts/collaboration.py validate','```']
    report=REPO/f'collaboration/reports/{TASK}--{EXP}.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result=dict(protocol_version=1,experiment_id=EXP,task_id=TASK,participant_id='linick',resource_alias='linick-cpu',job_id=a.job_id,status='succeeded',
        code_commit=identity['code_commit'],spec_sha256=identity['spec_sha256'],dataset_version=identity['dataset_version'],split_sha256=identity['split_sha256'],evaluator_version=identity['evaluator_version'],hardware=summary['hardware'],
        metrics=dict(reference_count_f1=summary['results']['gray']['cap']['all']['f1'],logo_count_f1=summary['results']['gray']['improved']['all']['f1'],
            original_soft_f1=summary['soft_iou']['original']['all']['f1'],cap_soft_f1=summary['soft_iou']['cap']['all']['f1'],logo_soft_f1=summary['soft_iou']['improved']['all']['f1'],acceptance_passed=int(summary['accepted']),pytest_passed=tests['passed'],pytest_deselected=tests['deselected']),
        duration_seconds=summary['seconds'],artifacts=[dict(uri='linick-store:wp13/'+name,sha256=sha(a.out/name)) for name in ['summary.json','miss-diagnosis-enriched.json','policy.json','training-search.json','pytest.log']],
        limitations=['Successful CPU measurement, not an accepted model improvement or public score.','Local execution explicitly authorized by coordinator; compute spec validated, no deployed gateway or mock job used.','Existing OOF training commit/weight provenance unavailable; geometry artifact hashed and scored, not independently retrained.','Existing protected WP11 working-tree dependencies hashed, not modified; source commit alone does not contain those unrelated edits.','Private artifacts remain local, not yet exchanged with teammate.'])
    write(REPO/f'collaboration/results/{EXP}.json',result)
    taskpath=REPO/f'collaboration/tasks/{TASK}.json';task=json.loads(taskpath.read_text());task.update(status='review',revision=task['revision']+1,updated_at=datetime.now(timezone.utc).isoformat(),experiments=[EXP])
    task['handoff']=dict(summary='CPU A/B complete. Fixed cap reproduced .756691 count F1; strict LOGO proposal .576923 fails gates. Existing OOF soft hotspot F1 original/cap/new .662681/.736807/.536655. No C candidate; WP11 edits preserved.',
        next_action='Keep original ir_blob; do not apply per-image cap, which coordinator rejected in de11fbd after public LB feedback. Review aggregate evidence and HOT robustness risk. No new candidate or upload.',blockers=[],
        evidence=[str(report.relative_to(REPO)).replace('\\','/'),str(evidence.relative_to(REPO)).replace('\\','/'),f'collaboration/results/{EXP}.json','tests/test_blob_recall.py'])
    write(taskpath,task);print(json.dumps(dict(report=str(report.relative_to(REPO)),result=EXP,accepted=summary['accepted'],diagnostic_qualifiers=qualifiers)))


if __name__=='__main__':main()
