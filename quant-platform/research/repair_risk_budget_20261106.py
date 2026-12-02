"""Re-run saved forecasts after the nominal95% float-comparison repair.

This is an engineering repair audit, not a new model search. Original frozen
predictions, parameters, model files, and root-level pre-repair artifacts remain.
"""
from __future__ import annotations
import argparse,importlib,hashlib,shutil,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json

WORKSPACE=Path(__file__).resolve().parents[2]
OUT=Path('reports/iter-v2/nominal95-repair-20261106')
ARCHIVE='archive-before-nominal95-fix-20261106'
MODULES=[
    ('R35','dip_budget_research'),
    ('R36','conditional_order_research'),
    ('R37','trigger_context_research'),
    ('R40','beta_residual_research'),
    ('R41','long_horizon_research'),
    ('R42','window_agreement_research'),
    ('R44','lower_quantile_research'),
    ('R46','market_relative_research'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path):
    absolute=Path(path).resolve()
    if not absolute.is_relative_to(WORKSPACE):raise ValueError(f'path outside verified workspace: {absolute}')
    return absolute


def saved_model_fingerprints(folder):
    """Known cache layouts only; no recursive source-data scan."""
    directories=[folder/'cache',folder/'h20/cache',folder/'h60/cache',folder/'matched/cache',folder/'augmented/cache']
    return {str(p):sha(p) for d in directories if d.is_dir() for p in d.glob('model-*.joblib') if p.is_file()}


def archive_root(folder):
    folder=checked(folder);dest=checked(folder/ARCHIVE)
    if dest.exists():
        if not (dest/'frozen.json').exists():raise ValueError(f'incomplete original archive: {dest}')
        if sha(dest/'frozen.json')!=sha(folder/'frozen.json'):raise ValueError('frozen registration changed since archived version')
        return dest
    dest.mkdir()
    for source in folder.iterdir():
        if source.is_file():shutil.copy2(checked(source),checked(dest/source.name))
    if not (dest/'returns.npy').exists():raise FileNotFoundError('original return matrix was not archived')
    return dest


def main():
    OUT.mkdir(parents=True,exist_ok=True);engine=Path('research/target_return_research.py');engine_hash=sha(engine);started=datetime.now(timezone.utc).isoformat()
    manifest_path=OUT/'manifest.json';previous=read_json(manifest_path) if manifest_path.exists() else {'modules':[]}
    completed={x['module']:x for x in previous.get('modules',[]) if x.get('complete') and x.get('engine_sha256_after')==engine_hash}
    manifest={'started_at':started,'repair':'float32(.95) is .949999988; nominal95% exposure must not trigger risk trimming or budget-specific new-buy sizing solely because of representation error',
      'engine_sha256':engine_hash,'engine_rule':'risk_budget_active=target_weight < .95-1e-7; no cost, equity clipping, data, model, threshold, or research prediction change',
      'repair_scope':'R35/R36/R37/R40/R41/R42/R44/R46 root artifacts only; no R48/R49/R50/R51/R52/R53 modifications',
      'new_alpha_hypotheses':0,'new_model_fits':0,'modules':[]}
    write_json(manifest_path,manifest)
    for round_,name in MODULES:
        mod=importlib.import_module('research.'+name);folder=checked(mod.OUT)
        if name in completed:
            manifest['modules'].append(completed[name]);write_json(manifest_path,manifest);print('repair previously complete',round_,flush=True);continue
        if not (folder/'search_status.json').exists() or not read_json(folder/'search_status.json').get('complete'):
            manifest['modules'].append({'round':round_,'module':name,'complete':False,'skipped':'no completed saved-forecast run'});write_json(manifest_path,manifest);continue
        # Some rules have no own model-prepare phase. Those with one must already be prepared.
        if hasattr(mod,'prepare') and not (folder/'prepared.json').exists():
            manifest['modules'].append({'round':round_,'module':name,'complete':False,'skipped':'prepared marker absent; fitting is prohibited in repair'});write_json(manifest_path,manifest);continue
        archive=archive_root(folder);old=np.load(archive/'returns.npy',mmap_mode='r');old_trials=pd.read_csv(archive/'trials.csv');params=mod.configurations()
        if len(params)!=len(old_trials):raise ValueError('configuration count differs from original archived run')
        if not old_trials.trial_id.to_numpy().tolist()==[p['trial_id'] for p in params]:raise ValueError('trial order differs from original archived run')
        frozen_hash=sha(folder/'frozen.json');prepared_hash=sha(folder/'prepared.json') if (folder/'prepared.json').exists() else None;models=saved_model_fingerprints(folder)
        entry={'round':round_,'module':name,'folder':str(folder),'archive':str(archive),'complete':False,'status':'rerunning saved forecasts only','configs':len(params),'frozen_sha256_before':frozen_hash,'model_files':len(models),'started_at':datetime.now(timezone.utc).isoformat()}
        manifest['modules'].append(entry);write_json(manifest_path,manifest)
        stale=[p.name for p in archive.iterdir() if p.is_file() and any(t in p.name.lower() for t in ['validation','ledger','walkforward','结论','highest','risk20','minute_fill'])]
        write_json(folder/'validation-superseded-by-nominal95-repair.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'reason':manifest['repair'],'old_derived_reports_superseded':stale,
          'archive':str(archive),'new_base_trial_results_pending':True,'prediction_and_model_parameters_unchanged':True,'requires_refresh':'re-export risk-arm trades, behavior ledgers, cost reports and walkforward against repaired engine before claiming current verification'})
        (folder/'numerical-repair-notice.md').write_text(f'''# 数值修正：名义95%预算

旧引擎把float32的95%误当成略低于95%的有效降风险预算，可能触发不应发生的减仓或预算分支。2026-11-06统一修正比较容差，原数据、费用、参数、模型和运行前预测保持不变。

旧根目录文件已完整复制到 `{ARCHIVE}`，没有移动或删除任何模型／缓存。受影响风险行的旧验证报告、逐笔导出与行为台账均已被本次工程修正取代，须用修正引擎重新导出才能作为当前证据。新trials.csv与returns.npy为修正后基准回测；本告示不会把修正当作新alpha或新参数搜索。
''',encoding='utf-8')
        began=time.perf_counter();original_prepare=getattr(mod,'prepare',None)
        if original_prepare is not None:
            def forbidden_prepare(*args,**kwargs):raise RuntimeError('model fitting/prepare is prohibited during saved-forecast numerical repair')
            mod.prepare=forbidden_prepare
        try:mod.run()
        finally:
            if original_prepare is not None:mod.prepare=original_prepare
        new=np.load(folder/'returns.npy',mmap_mode='r');new_trials=pd.read_csv(folder/'trials.csv')
        assert old.shape==new.shape
        if 'insurance' not in old_trials:raise ValueError('explicit insurance control column missing')
        control=old_trials.insurance.eq(0).to_numpy();risk=~control
        np.testing.assert_array_equal(np.asarray(new[control]),np.asarray(old[control]),err_msg=round_+' insurance0 control changed')
        changed=np.any(np.asarray(new)!=np.asarray(old),axis=1);diff=np.max(np.abs(np.asarray(new)-np.asarray(old)),axis=1)
        if round_=='R41':
            assert params[16]['insurance']==0
            np.testing.assert_array_equal(np.asarray(new[16]),np.asarray(old[16]),err_msg='critical R41trial16 baseline changed')
        assert sha(folder/'frozen.json')==frozen_hash,'original frozen prediction modified'
        if prepared_hash is not None:assert sha(folder/'prepared.json')==prepared_hash,'saved-model preparation marker changed'
        assert saved_model_fingerprints(folder)==models,'saved forecast model file changed'
        assert sha(engine)==engine_hash,'engine changed during numerical repair'
        stats=pd.DataFrame({'trial_id':old_trials.trial_id,'insurance':old_trials.insurance,'return_path_changed':changed,'max_absolute_daily_return_difference':diff,
          'old_cagr':old_trials.cagr,'new_cagr':new_trials.cagr,'old_drawdown':old_trials.drawdown,'new_drawdown':new_trials.drawdown})
        stats.to_csv(folder/'nominal95-repair-comparison.csv',index=False,encoding='utf-8-sig')
        entry.update({'complete':True,'status':'saved-forecast base trials rerun; derived reports superseded pending refresh','finished_at':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-began,
          'insurance0_control_rows':int(control.sum()),'controls_exact_unchanged':True,'insurance1_rows':int(risk.sum()),'changed_risk_rows':int(changed[risk].sum()),'changed_nonrisk_rows':int(changed[control].sum()),
          'max_absolute_daily_return_difference':float(diff.max()),'frozen_sha256_after':sha(folder/'frozen.json'),'models_unchanged':True,'engine_sha256_after':sha(engine),'new_model_fits':0,'new_alpha_hypotheses':0,
          'critical_trial16_exact_unchanged':True if round_=='R41' else None})
        write_json(folder/'nominal95-repair-result.json',entry)
        superseded=read_json(folder/'validation-superseded-by-nominal95-repair.json');superseded['new_base_trial_results_pending']=False;superseded['new_base_results']='trials.csv / returns.npy / years.csv and all-cost2.csv if originally provided';write_json(folder/'validation-superseded-by-nominal95-repair.json',superseded)
        with (folder/'numerical-repair-notice.md').open('a',encoding='utf-8') as f:
            f.write(f'\n本轮{len(params)}行已重跑，{int(control.sum())}行无保险对照逐日收益完全一致，{int(changed[risk].sum())}/{int(risk.sum())}行风险路径发生变化。原预测文件hash与保存模型均未变化。修正前后逐行比较见nominal95-repair-comparison.csv。旧验证及行为台账仍需另行刷新。\n')
        write_json(manifest_path,manifest);print('repaired',round_,len(params),'controls exact',int(control.sum()),'changed risk',int(changed[risk].sum()),'sec',round(entry['elapsed_seconds'],1),flush=True)
    manifest['complete']=all(x.get('complete') or x.get('skipped') for x in manifest['modules']);manifest['finished_at']=datetime.now(timezone.utc).isoformat();manifest['configs_rerun']=sum(x.get('configs',0) for x in manifest['modules'] if x.get('complete'));manifest['changed_risk_rows']=sum(x.get('changed_risk_rows',0) for x in manifest['modules']);write_json(manifest_path,manifest)


def mark_evidence_refreshed():
    """Clear only current-report staleness after all verification phases succeeded."""
    progress=read_json(OUT/'evidence-refresh-progress.json')
    assert progress['complete'] and len(progress['steps'])==6 and all(x['complete'] for x in progress['steps'])
    manifest=read_json(OUT/'manifest.json');assert manifest['complete'];engine=Path('research/target_return_research.py');current_engine=sha(engine)
    assert manifest['engine_sha256']==current_engine,'engine changed after the repaired base trials'
    reports=Path('reports/iter-v2/continuation-30-20');fingerprints=read_json(reports/'completion-code-fingerprints.json')['sha256']
    assert fingerprints[str(engine)]==current_engine,'canonical validation did not use the repaired engine'
    ledger=pd.read_csv(reports/'trial-ledger.csv');checks=[];now=datetime.now(timezone.utc).isoformat()
    for item in manifest['modules']:
        if not item.get('complete'):continue
        folder=Path(item['folder']);f=pd.read_csv(folder/'trials.csv');actual=ledger[ledger.direction.eq(folder.name)].sort_values('trial_id')
        assert len(actual)==len(f)==item['configs']
        np.testing.assert_array_equal(actual.trial_id.to_numpy(),f.trial_id.to_numpy())
        np.testing.assert_allclose(actual.cagr,f.cagr,rtol=0,atol=1e-12);np.testing.assert_allclose(actual.drawdown,f.drawdown,rtol=0,atol=1e-12)
        assert actual.behavior_hash.notna().all();validation=read_json(folder/'validation.json');assert validation['configs']==len(f)
        assert sha(folder/'frozen.json')==item['frozen_sha256_before'],'original prediction changed during evidence refresh'
        old=read_json(folder/'validation-superseded-by-nominal95-repair.json');old.update({'superseded':False,'current_root_reports_superseded':False,'current_derived_evidence_refreshed':True,
          'evidence_refreshed_at':now,'archived_pre_repair_reports_remain_historical_only':True,'requires_refresh':False,'refreshed_evidence':['validation.json','highest/risk20 trade and cost exports','continuation-30-20/trial-ledger.csv','walkforward.json','continuation-30-20/研究证据汇总.md'],
          'repair_history_preserved':True,'current_engine_sha256':current_engine})
        write_json(folder/'validation-superseded-by-nominal95-repair.json',old)
        notice=folder/'numerical-repair-notice.md';tag='## 修正后证据已刷新'
        if tag not in notice.read_text(encoding='utf-8'):
            with notice.open('a',encoding='utf-8') as out:
                out.write(f'\n{tag}\n\n{now}：已依次重做32轮历史验证、逐笔与费用导出、实际成交行为台账、按过去选择的年度记录和汇总报告。当前根目录验证可按修正引擎阅读；归档中的旧版仍仅供历史审计，不作为当前结果。原冻结预测hash保持一致。\n')
        item['derived_evidence_refreshed']=True;item['derived_evidence_refreshed_at']=now;item['status']='repaired base results and derived historical evidence refreshed; archived originals retained'
        checks.append({'round':item['round'],'rows':len(f),'ledger_cagr_drawdown_matches':True,'action_hashes_present':True,'frozen_prediction_unchanged':True})
    follow=[]
    for folder in ['risk-continuation-20261106','shared-rotation-20261106','rank-refill-20261106']:
        p=Path('reports/iter-v2')/folder;f=read_json(p/'walkforward-result.json');assert f['complete'];assert f['source_fingerprints_at_validation_start']==f['fingerprints_at_completion'];assert f['fingerprints_at_completion']['execution_engine']==current_engine
        selections=pd.read_csv(p/'walkforward-selections.csv');assert len(selections)==5;assert (selections.training_end<selections.first_test_day).all()
        follow.append({'folder':folder,'folds':5,'past_only_selection':True,'engine_matches_repair':True})
    manifest['derived_evidence_refresh_complete']=True;manifest['derived_evidence_refreshed_at']=now;write_json(OUT/'manifest.json',manifest)
    write_json(OUT/'evidence-refresh-verification.json',{'timestamp':now,'complete':True,'repaired_engine_sha256':current_engine,'historical_modules':checks,'R48_R49_R50_annual_followup':follow,'new_model_fits':0,'new_alpha_hypotheses':0,'original_registration_files_unchanged':True,'archive_history_retained':True})
    print('Evidence refresh verified and current-risk-report superseded flags cleared for',len(checks),'modules; 15 R48/R49/R50 annual folds verified.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mark-refreshed',action='store_true');args=parser.parse_args()
    mark_evidence_refreshed() if args.mark_refreshed else main()
