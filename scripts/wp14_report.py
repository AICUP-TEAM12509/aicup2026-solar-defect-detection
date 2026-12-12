"""Aggregate-only WP14 staged report; never publish private predictions or text."""
import argparse,hashlib,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
TASK='linick-wp14-ir-relative-cnn';EXP='linick-20261117-wp14-stage1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def n(value):return f'{value:.6f}'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--job-id',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    s=json.loads((a.out/'stage1-summary.json').read_text());identity=json.loads((a.out/'identity.json').read_text());prep=json.loads((a.out/'prepare-summary.json').read_text())
    spec=json.loads((REPO/'configs/experiments/linick-wp14-stage1.json').read_text())
    if sha(REPO/'configs/experiments/linick-wp14-stage1.json')!=identity['spec_sha256']:raise ValueError('Spec changed since experiment')
    pytest=re.search(r'(\d+) passed, (\d+) deselected.*?in ([0-9.]+)s',(a.out/'pytest-final.log').read_text(encoding='utf-8'))
    if not pytest:raise ValueError('Passing general pytest log required')
    tests=dict(passed=int(pytest[1]),deselected=int(pytest[2]),seconds=float(pytest[3]),cuda_disabled=True)
    stem=TASK+'--'+EXP
    evidence=Path('collaboration/evidence')/(stem+'.json');report=Path('collaboration/reports')/(stem+'.md');result=Path('collaboration/results')/(EXP+'.json')
    actual_dataset='train-manifest-ir-pixels-sha256:'+hashlib.sha256((identity['manifest_sha']+identity['ir_pixel_manifest_sha256']).encode()).hexdigest()
    if actual_dataset!=spec['dataset_version']:raise ValueError('Dataset pixel identity differs')
    validation=dict(dataset_version=actual_dataset,split_sha256=identity['split_sha256'],evaluator_version='official-soft-tiou-sha256:'+identity['dependencies']['src/aicup_solar/official_scoring.py']+';wp14-sufficient-statistics-v1')
    overlap=json.loads((a.out/'decision-overlap.json').read_text())
    public=dict(summary=s,source=identity,preparation=prep,tests=tests,validation=validation,decision_overlap=overlap,report_code_sha256=sha(__file__))
    dump(REPO/evidence,public)
    lines=['# WP14 第一階段：相對通道＋色盤增強', '',f'Task `{TASK}`；experiment `{EXP}`；owner linick。', '',
        '本報告只涵蓋協調者核准的第一階段，單base seed42、既有三個group折；沒有將1seed結果稱為平均±SD或正式通過2SD。', '',
        f"第一階段門檻：{'通過，可進第二階段；尚非候選採用。' if s['stage1_pass'] else '未通過，依指令停止，不跑第二階段、不產生候選。'}", '',
        '## 1．實作與前處理', '',
        '獨立新增relative_ir，不修改WP11的module_cls/pipeline。ResNet34原3通道保持預訓練權重，另加兩通道conv權重0、mean0/std1。測試證明初始logits等於RGB模型，非隨機初始化額外權重造成的基線差。',
        '兩個相對通道：扣重複結構後的top-hat／同圖peak MAD，以及對稱canonical模組網格的亮度差／同圖位置MAD。都不以GT挑正常參考，MAD floor3、縮放1/8與clip；訊號嵌入margin.25的模組內框，context0。翻轉與透視擾動同時作用於五通道。',
        '每張完整訓練圖每epoch用固定seed抽一次p=.5色盤增強，INFERNO/MAGMA/HOT/JET/灰階等機率，JPEG整數q60–95；編碼後才重算classifier_view、相對通道與blob z。預先建立逐epoch快取是同一抽樣的離線執行，不是用灰階通道冒充上色後通道。驗證q90，同一組門檻套四種模式。', '',
        '## 2．訓練與內層校準', '',
        '主變體與新訓練的WP7設定對照均使用12epochs×300iterations、batch64、AdamW lr5e-4、OneCycle、AMP，96×160 margin.25，異常抽樣機率.3；baseline沿用mc.augment，主變體不再對重算後通道作不同步gamma。這是整體方案比較，尚未做relative-only消融。',
        '外層為固定三fold，base seed42加fold序號；內層僅seed42。剩餘兩個完整group折互相訓練／驗證，包含正常group。每個variant的三個singleton-fold內層模型可共用，外層另外重訓；全程12個模型序列執行。門檻只看相應內層預測，四種模式官方soft F1等權平均挑單一閾值，平手選較高者。CNN與CNN∪blob8各自校準，不按外折或色盤重調。',
        '另核對字面上的「現行CNN」：既有IR-fold0/1/2權重、原固定.5門檻，以及其blob8聯集；只加推論，不訓練或調參。這是原工單指定對照的補充核驗，比只看同設定新訓練的模型更完整；加入它只可能提高最強對照，不會使主變體更容易過門檻。三個checkpoint及機率SHA、控制腳本SHA另記evidence。', '',
        '|方法|灰階F1|INFERNO F1|MAGMA F1|HOT F1|三上色平均|','|---|---:|---:|---:|---:|---:|']
    for name,values in s['results'].items():lines.append('|'+name+'|'+'|'.join(n(values[m]['f1']) for m in ['gray','INFERNO','MAGMA','HOT'])+'|'+n(s['recolour_mean'][name])+'|')
    lines+=['',f"最強對照 `{s['strongest_control']}` 上色平均{n(s['recolour_mean'][s['strongest_control']])}；最高主變體 `{s['best_main']}` 為{n(s['recolour_mean'][s['best_main']])}，差{n(s['recolour_mean'][s['best_main']]-s['recolour_mean'][s['strongest_control']])}。這是完整OOF集合先算F1、再對三上色模式等權平均；另列逐折數字，沒有把不等大小fold混充等樣本數。兩個主輸出都在事前spec列出，不是事後新增方法。", '',
        '|方法／模式|預測數|soft precision|soft recall|hotspot F1|','|---|---:|---:|---:|---:|']
    for name,values in s['results'].items():
        for mode,v in values.items():lines.append(f"|{name}/{mode}|{v['pred']}|{n(v['precision'])}|{n(v['recall'])}|{n(v['f1'])}|")
    lines+=['', '|fold|方法|校準機率門檻|灰階F1|三上色F1平均|','|---|---|---:|---:|---:|']
    for row in s['folds']:
        for name,values in row['metrics'].items():
            t=row['thresholds'].get(name,{}).get('value');threshold='z8' if t is None else str(t)
            mean=sum(values[m]['f1'] for m in ['INFERNO','MAGMA','HOT'])/3
            lines.append(f"|{row['fold']}|{name}|{threshold}|{n(values['gray']['f1'])}|{n(mean)}|")
    lines+=['', '## 3．融合、第二階段與候選', '',
        '可選logistic融合未做；本階段CNN∪blob8為既有不降機率合併的決策等價形式，無cap、無eo_speckle。沒有用test影像或排行榜作門檻選擇。',
        '額外核對逐模組決策：gray/INFERNO/MAGMA/HOT的主變體∪blob8與現行CNN∪blob8全部完全相同，四模式changed=0。主變體在blob8之外各多0/0/1/2個預測，現行CNN也已包含相同模組，因此不是僅分數偶然相同。單CNN的上色改善沒有增加現有組合的召回。',
        ('第一階段有正向訊號，依核准流程應繼續第二階段；此報告本身不代表工作已全部完成。' if s['stage1_pass'] else '第一階段未高於最強對照，依協調者明示停止。未跑另外兩seed、來源留出、logistic融合、final fit或測試集推論／reassemble。沒有候選SHA或物件差異，因為沒有產生候選。'), '',
        '正式第二階段規則保持：固定三折上色的三seed配對差平均>2×sample SD；來源留出平均差≥0；灰階平均退步≤.02。沒有拿第一階段單seed變動當SD，也沒有用灰階改善抵銷主判準失敗。', '',
        '## 4．資源、測試與來源限制', '',
        f"CPU快取建立{prep['seconds']:.2f}秒，{prep['bytes']:,}bytes；數值程序code commit `{identity['code_commit']}`、spec SHA `{identity['spec_sha256']}`。GPU保守wall time累計{s['gpu_budget']['seconds']:.2f}秒（{s['gpu_budget']['seconds']/3600:.4f}小時），包含模型初始化、載入及四模式推論，未超8小時。", '',
        '|模型序號|耗時秒|PyTorch峰值配置顯存GiB|','|---|---:|---:|']
    for i,model in enumerate(s['models']):lines.append(f"|{i+1}|{model['seconds']:.2f}|{model['peak_vram_bytes']/2**30:.3f}|")
    lines+=['',f"CPU一般pytest {tests['passed']} passed、{tests['deselected']} deselected，{tests['seconds']:.2f}秒。新增測試涵蓋零權重logits、重算色盤通道、context對齊、固定seed、內外層閾值隔離、逐epoch bank與索引隔離，以及soft-IoU全子集對照。另對三份真實資料銀行從原圖重跑，RGB與相對通道均逐位元一致（bank-verification.log）。未使用computer use或上傳任何影像。", '',
        'WDDM的compute-apps查詢會混入桌面C+G，因此GPU guard改讀typed process table，阻擋外部C及Python/WSL C+G，再查可用顯存；不殺任何程序。每模型、每iteration、每inference batch都有預算檢查；真正訓練開始前已重新pin來源。CPU銀行初始建置commit與GPU執行commit之間只改guard及測試，relative_ir內容SHA不變；prepare-identity另留本地。',
        '收尾只加I/O保護：來源或資料變更時禁止pin將舊銀行重新認領；中斷而缺完整record的權重／機率檔禁止覆寫。新增測試最初因fixture缺identity.json出現FileNotFoundError，補齊fixture後重跑，失敗日誌另留本地。這些保護在數值實驗之後加入，不把它們冒充已執行的訓練版本，沒有因此重訓。',
        '字面現行權重對照的推論helper在主要訓練完成後執行，以code SHA綁定並隨收尾commit公布；它不是f0096dd主要訓練commit的一部分。固定權重、.5門檻，沒有由此新增訓練或可調參數；因此增加這個對照只會使採用條件更嚴。',
        '資料版本由manifest及訓練IR原圖像素SHA重新核對；split、evaluator、每模型權重與機率檔SHA見evidence。所有private bank、模型、逐模組預測、標註、reason及日誌留本地，Git只含程式／設定／數值統計。',
        '舊OOF幾何缺完整訓練commit／權重manifest，且內層不重訓splitter。既有固定幾何為兩種分類方法共用，不宣稱端到端內層分割隔離；官方類別分數只評hotspot，不冒充總分或文字分數。WP11預先存在的dirty依賴固定SHA，不納入本輪commit，沒有改動或刪除。',
        '本地直接執行由協調者授權；compute spec只作契約驗證，沒有部署gateway、沒有mock成功紀錄，也沒有宣稱這個本地task commit形成分散式鎖。私有產物尚未交換。', '',
        '## 待確認', '',
        '沒有為了達標放寬門檻或追加模型。若本階段失敗後仍要探索relative-only／不同色盤或融合，須另有工單；不可把本次單seed結果改稱正式泛化改善。既有OOF來源完整性仍待補。', '',
        '可延續的工程紀錄：palette/JPEG必須在完整影像重算相對特徵；額外通道需對齊margin內框並獨立正規化；Windows GPU程序查詢不得將所有桌面C+G當訓練。', '',
        '新重現必須選新的輸出目錄，不覆蓋本次銀行／權重。新pin會記錄當下commit；本次原數值版本與spec SHA仍以上述來源欄位為準。', '',
        '```powershell','conda run -n aicup-solar python -I scripts/wp14_relative_cnn.py pin --out <new-private-output>',
        'conda run -n aicup-solar python -I scripts/wp14_relative_cnn.py prepare --out <new-private-output>',
        'conda run -n aicup-solar python -I scripts/wp14_relative_cnn.py stage1 --out <new-private-output>',
        'conda run -n aicup-solar python -I scripts/wp14_current_control.py --out <new-private-output>',
        'conda run -n aicup-solar python -I scripts/wp14_verify_overlap.py --out <new-private-output>',
        'python -I scripts/collaboration.py validate','```','']
    (REPO/report).write_text('\n'.join(lines),encoding='utf-8')
    artifacts=[dict(uri='linick-store:wp14/'+name,sha256=sha(a.out/name)) for name in ['identity.json','prepare-identity.json','prepare-summary.json','stage1-summary.json','gpu-budget.json','pytest-final.log','pytest-fixture-failure.log','stage1.log','current-control.log','bank-verification.log','blob-controls.log','decision-overlap.json']]
    metrics={name+'_recolour_f1':v for name,v in s['recolour_mean'].items()};metrics.update(stage1_pass=int(s['stage1_pass']),pytest_passed=tests['passed'],gpu_hours=s['gpu_budget']['seconds']/3600)
    dump(REPO/result,dict(protocol_version=1,experiment_id=EXP,task_id=TASK,participant_id='linick',resource_alias='linick-gpu',job_id=a.job_id,status='succeeded',code_commit=identity['code_commit'],spec_sha256=identity['spec_sha256'],**validation,hardware='RTX 5070 Ti 16GB Windows WDDM; AMP',metrics=metrics,duration_seconds=s['gpu_budget']['seconds'],artifacts=artifacts,limitations=['Stage1 single base seed only; no sample SD or formal 2SD acceptance.','Existing fixed OOF geometry shared; producer provenance and fully nested splitter isolation unavailable.','Frozen pre-existing dirty WP11 dependency hashes, unchanged; not in experiment commit.','Private artifacts local only; direct serial GPU authorization, not deployed compute gateway.','First-stage failure explicitly stops stage2 and candidate generation.','Additional literal-control inference helper SHA-bound and published at closeout; not part of primary training commit.','Post-run I/O guards tested separately, not retroactively claimed as measured training code.']))
    taskpath=REPO/'collaboration/tasks'/(TASK+'.json');task=json.loads(taskpath.read_text());task.update(revision=task['revision']+1,status='running' if s['stage1_pass'] else 'review',updated_at=datetime.now(timezone.utc).isoformat(),validation=validation)
    if EXP not in task['experiments']:task['experiments'].append(EXP)
    task['handoff']=dict(summary=f"Stage1 complete; gate={s['stage1_pass']}; best main recolour F1={s['recolour_mean'][s['best_main']]:.6f}; strongest control={s['recolour_mean'][s['strongest_control']]:.6f}; GPU hours={s['gpu_budget']['seconds']/3600:.4f}.",next_action='Continue authorized stage2; no candidate yet.' if s['stage1_pass'] else 'Stop per coordinator first-stage rule. Keep existing uncapped pipeline. No stage2, no candidate, no upload.',blockers=[],evidence=[str(path).replace('\\','/') for path in [report,evidence,result]]+['tests/test_relative_ir.py','tests/test_gpu_guard.py','tests/test_wp14_dataset.py','tests/test_wp14_safety.py'])
    dump(taskpath,task);print(json.dumps(dict(report=str(report),stage1_pass=s['stage1_pass'],tests=tests)))


if __name__=='__main__':main()
