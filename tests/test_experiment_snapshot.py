import pytest
from test_wp8_audit import script


def test_live_source_edits_cannot_change_a_running_experiment_snapshot(tmp_path,monkeypatch):
    cli=script('run_anomaly_screen');repo=tmp_path/'repo';(repo/'scripts').mkdir(parents=True);(repo/'src/aicup_solar').mkdir(parents=True)
    for name in ['anomaly_validate.py','module_cls.py','module_split.py']:(repo/'scripts'/name).write_text('version=1')
    source=repo/'src/aicup_solar/example.py';source.write_text('version=1')
    monkeypatch.setattr(cli,'__file__',str(repo/'scripts/run_anomaly_screen.py'))
    output=tmp_path/'runs';output.mkdir()
    frozen,digest=cli.freeze_code(output)
    source.write_text('version=2')
    again,actual=cli.freeze_code(output)
    assert again==frozen and actual==digest
    assert (frozen/'src/aicup_solar/example.py').read_text()=='version=1'
    (frozen/'src/aicup_solar/example.py').write_text('tampered')
    with pytest.raises(ValueError,match='Immutable'):cli.freeze_code(output)


def test_confirmation_entrypoint_imports_sibling_script_in_isolated_mode(tmp_path):
    import subprocess,sys
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-I',str(repo/'scripts/run_anomaly_confirm.py'),
        '--output',str(tmp_path),'--modality','IR','--recipes','relative'],capture_output=True,text=True)
    # It must get past the sibling import, but must not start a private training
    # when this synthetic output lacks the requested crop bank.
    assert 'ModuleNotFoundError' not in result.stderr
    assert result.returncode!=0 and (tmp_path/'confirm-code-v2/screen-code.json').exists()


def test_code_snapshots_cannot_write_into_repo_or_original_data(tmp_path,monkeypatch):
    from pathlib import Path
    cli=script('run_anomaly_screen');repo=tmp_path/'repo'
    monkeypatch.setattr(cli,'__file__',str(repo/'scripts/run_anomaly_screen.py'))
    with pytest.raises(ValueError,match='outside repo'):cli.freeze_code(repo/'cache')
    with pytest.raises(ValueError,match='original data'):cli.freeze_code(Path('D:/aicup-solar/data/forbidden-code'))
