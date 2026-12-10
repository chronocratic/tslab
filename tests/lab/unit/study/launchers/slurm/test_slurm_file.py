"""The ``slurm.sh`` file of a study: its commands, its bash and its write after a submit."""

# ruff: noqa: S603, S607 # why: the tests run bash and the fake SLURM tools

import dataclasses
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any

import pytest

from tests.lab.unit.study.configs import grid
from tests.lab.unit.study.helpers import context, jobs_of, no_sleep, study_directory, submit_study
from tests.support.fake_slurm import FakeSlurm
from tslab.lab.core.status import utc_now_iso
from tslab.lab.enums import LauncherKind
from tslab.lab.jobs.slurm import CommandValues, SLURM_COMMANDS
from tslab.lab.study import Study
from tslab.lab.study.commands.submit import submit
from tslab.lab.study.launchers.slurm import backend as slurm_backend
from tslab.lab.study.launchers.slurm.records import SlurmJobRecord
from tslab.lab.study.launchers.slurm.slurm_file import (
    command_values,
    SLURM_FILE,
    slurm_file_text,
    write_slurm_file,
)
from tslab.lab.study.records import append_job, JobKind, submission_in_progress

STUDY = Study(name='aug', grids={'a': grid(short_name='a', job_name='{short_name}_{seed}')})
VALUES = CommandValues(job_ids=('1000', '1001'), width=8, start='2026-11-01')


def _record(
    *, job_id: str, time: str, kind: JobKind = JobKind.RUN, job_name: str | None = None
) -> SlurmJobRecord:
    return SlurmJobRecord(
        kind=kind,
        submission_id='s1',
        time=time,
        launcher=LauncherKind.SLURM,
        job_id=job_id,
        job_file=1,
        tasks=(),
        job_name=job_name,
    )


def _install(*, folder: Path, ids: tuple[str, ...] = ('1000', '1001')) -> Path:
    """Record the ids as submissions and write ``slurm.sh`` next to them."""
    for number, job_id in enumerate(ids):
        append_job(
            path=folder / 'submissions.jsonl',
            record=_record(job_id=job_id, time=f'2026-11-02T10:00:{number:02d}+00:00'),
        )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / SLURM_FILE
    path.write_text(
        slurm_file_text(study=STUDY, values=VALUES, records_path=folder / 'submissions.jsonl')
    )
    return path


def test_slurm_file_defines_every_command_and_no_tool_name(tmp_path: Path) -> None:
    text = slurm_file_text(study=STUDY, values=VALUES, records_path=tmp_path / 'submissions.jsonl')
    for command in SLURM_COMMANDS:
        assert f'# {command.name}: {command.description}' in text
        assert f'\n{command.name}() {{' in text
    assert not re.search(r'^(squeue|sacct|seff|sstat|sprio|scontrol)\(\)', text, re.MULTILINE)


def test_slurm_file_is_valid_bash(tmp_path: Path) -> None:
    path = _install(folder=tmp_path)
    result = subprocess.run(['bash', '-n', str(path)], check=False)
    assert result.returncode == 0


def _run_bash(*, path: Path, call: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source {shlex.quote(str(path))} && {call}'],
        capture_output=True,
        text=True,
        check=False,
    )


def test_slurm_file_squeue_with_no_live_jobs(tmp_path: Path, fake: FakeSlurm) -> None:
    fake.set_answers('sacct', [{'stdout': '1000|COMPLETED\n1001|COMPLETED\n'}])
    path = _install(folder=tmp_path)
    result = _run_bash(path=path, call='squeue-full-name')
    assert (result.returncode, result.stdout) == (0, '')
    assert fake.calls('squeue') == []


def test_slurm_file_squeue_gets_live_ids_and_width(tmp_path: Path, fake: FakeSlurm) -> None:
    fake.set_answers('sacct', [{'stdout': '1000|COMPLETED\n1001_2|RUNNING\n'}])
    fake.set_answers('squeue', [{'stdout': 'row\n'}])
    path = _install(folder=tmp_path)
    result = _run_bash(path=path, call='squeue-full-name')
    assert (result.returncode, result.stdout) == (0, 'row\n')
    [call] = fake.calls('squeue')
    assert call[:3] == ['--array', '--jobs', '1001']
    assert '%.8j' in call[3]


def test_slurm_file_squeue_falls_back_and_tolerates_purged_ids(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    fake.set_answers('sacct', [{'exit': 1}])
    fake.set_answers('squeue', [{'exit': 1, 'stderr': 'Invalid job id specified'}])
    path = _install(folder=tmp_path)
    assert _run_bash(path=path, call='squeue-full-name').returncode == 0
    assert fake.calls('squeue')[0][:3] == ['--array', '--jobs', '1000,1001']


def test_slurm_file_per_job_command_runs_once_per_id(tmp_path: Path, fake: FakeSlurm) -> None:
    path = _install(folder=tmp_path)
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


def test_command_values_width_and_start(tmp_path: Path) -> None:
    study = Study(
        name='aug', grids={'a': grid(short_name='a_long_name_of_19', job_name='{short_name}')}
    )
    folder = tmp_path / '.study'
    append_job(
        path=folder / 'submissions.jsonl',
        record=_record(job_id='1000', time='2026-11-02T10:00:00+00:00'),
    )
    append_job(
        path=folder / 'submissions.jsonl',
        record=_record(job_id='1001', time='2026-11-03T10:00:00+00:00'),
    )
    append_job(
        path=folder / 'submissions.jsonl',
        record=_record(job_id='1000', time='2026-11-03T11:00:00+00:00'),
    )
    assert command_values(study=study, study_folder=folder) == CommandValues(
        job_ids=('1000', '1001'), width=len('a_long_name_of_19'), start='2026-11-01'
    )


def test_command_values_width_follows_recorded_job_names(tmp_path: Path) -> None:
    # why: a job from a submit with an older, longer template must not be cut
    folder = tmp_path / '.study'
    append_job(
        path=folder / 'submissions.jsonl',
        record=_record(
            job_id='1000', time='2026-11-02T10:00:00+00:00', job_name='an_older_and_longer_job_name'
        ),
    )
    append_job(
        path=folder / 'submissions.jsonl',
        record=_record(job_id='1001', time='2026-11-02T10:00:00+00:00'),
    )
    values = command_values(study=STUDY, study_folder=folder)
    assert values.width == len('an_older_and_longer_job_name')


def test_submit_writes_slurm_file_that_reads_the_records(project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    folder = study_directory(project=project) / '.study'
    assert jobs_of(project=project)
    result = _run_bash(path=folder / SLURM_FILE, call='seff-all')
    assert result.returncode == 0
    assert fake.calls('seff') == [['1000']]


def test_slurm_file_exists_before_the_first_sbatch(
    project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    slurm_file = study_directory(project=project) / '.study' / SLURM_FILE
    seen: list[bool] = []
    real_launch = slurm_backend.launch

    def checking_launch(**kwargs: Any) -> Any:  # noqa: ANN401 # why: a pass-through spy
        seen.append(slurm_file.exists())
        return real_launch(**kwargs)

    monkeypatch.setattr(slurm_backend, 'launch', checking_launch)
    submit_study(project=project)
    assert seen == [True]


def test_dry_run_writes_no_slurm_file(project: Path, fake: FakeSlurm) -> None:
    code = submit(
        context=context(project=project, machine_file='cluster.toml'),
        include_done=False,
        dry_run=True,
        extra_args=(),
        sleep=no_sleep,
    )
    assert code == 0
    assert not (study_directory(project=project) / '.study' / SLURM_FILE).exists()


def test_write_slurm_file_returns_the_path(tmp_path: Path) -> None:
    folder = tmp_path / '.study'
    append_job(path=folder / 'submissions.jsonl', record=_record(job_id='7', time=utc_now_iso()))
    assert write_slurm_file(study=STUDY, study_folder=folder) == folder / SLURM_FILE


def test_write_failure_warns_and_the_submit_goes_on(
    project: Path,
    fake: FakeSlurm,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def refuse(**_kwargs: object) -> Path:
        message = 'disk full'
        raise OSError(message)

    monkeypatch.setattr(slurm_backend, 'write_slurm_file', refuse)
    with caplog.at_level('WARNING'):
        submit_study(project=project)
    assert 'could not write the SLURM commands file: disk full' in caplog.text
    assert jobs_of(project=project)


def test_slurm_file_sees_a_record_appended_after_the_write(tmp_path: Path, fake: FakeSlurm) -> None:
    path = _install(folder=tmp_path, ids=('1000',))
    append_job(
        path=tmp_path / 'submissions.jsonl',
        record=_record(job_id='1002', time='2026-11-02T11:00:00+00:00'),
    )
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1000'], ['1002']]


def test_slurm_file_skips_local_ids_and_keeps_first_seen_order_once(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    folder = tmp_path
    records = folder / 'submissions.jsonl'
    local = _record(job_id='host-123-4', time='2026-11-02T10:00:00+00:00')
    append_job(path=records, record=dataclasses.replace(local, launcher=LauncherKind.LOCAL))
    for job_id in ('1001', '1000', '1001'):
        append_job(path=records, record=_record(job_id=job_id, time='2026-11-02T11:00:00+00:00'))
    path = _install(folder=folder, ids=())
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1001'], ['1000']]


def test_slurm_file_without_records_returns_zero_and_prints_nothing(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    path = _install(folder=tmp_path, ids=())
    result = _run_bash(path=path, call='squeue-full-name')
    assert (result.returncode, result.stdout, result.stderr) == (0, '', '')
    assert fake.calls('squeue') == []
    assert fake.calls('sacct') == []


def test_slurm_file_errors_when_the_records_folder_is_gone(tmp_path: Path, fake: FakeSlurm) -> None:
    # why: eval of the text has no sourced file, so only the baked path is left, and it is gone
    copy = tmp_path / 'copy.sh'
    copy.write_text(
        slurm_file_text(
            study=STUDY, values=VALUES, records_path=tmp_path / 'gone' / 'submissions.jsonl'
        )
    )
    for call in ('squeue-full-name', 'seff-all'):
        result = subprocess.run(
            ['bash', '-c', f'eval "$(cat {shlex.quote(str(copy))})" && {call}'],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 1
        assert 'not found; submit again or use tslab study slurm' in result.stderr
    assert fake.calls('squeue') == []


def _moved(*, tmp_path: Path) -> Path:
    """Write the file, then move the whole ``.study`` folder; return the moved file."""
    original = tmp_path / 'one' / '.study'
    _install(folder=original)
    target = tmp_path / 'two'
    target.mkdir()
    original.rename(target / '.study')
    return target / '.study' / SLURM_FILE


def test_slurm_file_finds_the_records_after_the_folder_moved_in_bash(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    path = _moved(tmp_path=tmp_path)
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


@pytest.mark.skipif(shutil.which('zsh') is None, reason='needs zsh')
def test_slurm_file_finds_the_records_after_the_folder_moved_in_zsh(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    path = _moved(tmp_path=tmp_path)
    result = subprocess.run(
        ['zsh', '-c', f'source {shlex.quote(str(path))} && seff-all'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


def test_slurm_file_sourced_with_a_relative_path_finds_the_records(
    tmp_path: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _moved(tmp_path=tmp_path)
    monkeypatch.chdir(path.parent)
    result = _run_bash(path=Path(SLURM_FILE), call='seff-all')
    assert result.returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


def test_slurm_file_leaves_no_helper_variable_behind(tmp_path: Path) -> None:
    path = _install(folder=tmp_path)
    result = _run_bash(path=path, call='echo "[${_tslab_here-unset}][${_tslab_dir-unset}]"')
    assert result.stdout == '[unset][unset]\n'


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_slurm_file_errors_when_the_records_file_cannot_be_read(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    path = _install(folder=tmp_path)
    records = tmp_path / 'submissions.jsonl'
    records.chmod(0o000)
    try:
        result = _run_bash(path=path, call='squeue-full-name')
    finally:
        records.chmod(0o600)
    assert result.returncode == 1
    assert f'slurm.sh: cannot read {records.resolve()}' in result.stderr
    assert fake.calls('squeue') == []


def test_slurm_file_ignores_an_empty_job_id(tmp_path: Path, fake: FakeSlurm) -> None:
    path = _install(folder=tmp_path, ids=('1000',))
    with (tmp_path / 'submissions.jsonl').open('a') as handle:
        handle.write('{"job_id": "", "kind": "run"}\n')
    append_job(
        path=tmp_path / 'submissions.jsonl',
        record=_record(job_id='1001', time='2026-11-02T11:00:00+00:00'),
    )
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


def test_submit_writes_slurm_file_while_holding_submission_lock(
    project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: list[bool] = []
    real_write = slurm_backend.write_slurm_file

    def spy(*, study: Study, study_folder: Path) -> Path:
        held.append(submission_in_progress(study_folder=study_folder))
        return real_write(study=study, study_folder=study_folder)

    monkeypatch.setattr(slurm_backend, 'write_slurm_file', spy)
    submit_study(project=project)
    assert held == [True]


def test_slurm_file_quotes_a_records_path_with_spaces(tmp_path: Path, fake: FakeSlurm) -> None:
    path = _install(folder=tmp_path / 'a folder', ids=('1000',))
    assert _run_bash(path=path, call='seff-all').returncode == 0
    assert fake.calls('seff') == [['1000']]


def test_command_values_skip_local_job_ids(tmp_path: Path) -> None:
    folder = tmp_path / '.study'
    path = folder / 'submissions.jsonl'
    append_job(path=path, record=_record(job_id='1000', time='2026-11-02T10:00:00+00:00'))
    local = _record(job_id='host-123-4', time='2026-11-02T11:00:00+00:00')
    append_job(path=path, record=dataclasses.replace(local, launcher=LauncherKind.LOCAL))
    assert command_values(study=STUDY, study_folder=folder).job_ids == ('1000',)


def test_slurm_file_per_job_exit_code_is_the_worst_one(tmp_path: Path, fake: FakeSlurm) -> None:
    fake.set_answers('seff', [{'exit': 1, 'stderr': 'bad'}, {'exit': 0}])
    path = _install(folder=tmp_path)
    assert _run_bash(path=path, call='seff-all').returncode == 1


def test_slurm_file_fallback_tolerates_purged_ids_for_every_live_tool(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    fake.set_answers('sacct', [{'exit': 1}])
    fake.set_answers('scontrol', [{'exit': 1, 'stderr': 'Invalid job id specified'}])
    path = _install(folder=tmp_path)
    assert _run_bash(path=path, call='scontrol-show').returncode == 0


@pytest.mark.skipif(shutil.which('zsh') is None, reason='needs zsh')
def test_slurm_file_per_job_command_works_in_zsh(tmp_path: Path, fake: FakeSlurm) -> None:
    path = _install(folder=tmp_path)
    result = subprocess.run(
        ['zsh', '-c', f'source {path} && seff-all'], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert fake.calls('seff') == [['1000'], ['1001']]


def test_slurm_file_fallback_says_that_sacct_did_not_answer(
    tmp_path: Path, fake: FakeSlurm
) -> None:
    fake.set_answers('sacct', [{'exit': 1}])
    path = _install(folder=tmp_path)
    result = _run_bash(path=path, call='squeue-stock')
    assert 'sacct did not answer; asking every recorded job id' in result.stderr


def test_slurm_file_says_which_study_it_is_for_on_a_tty(tmp_path: Path) -> None:
    study = Study(name='demo', grids={'a': grid(short_name='a', job_name='{short_name}')})
    text = slurm_file_text(study=study, values=VALUES, records_path=tmp_path / 'submissions.jsonl')
    message = shlex.quote('slurm.sh: SLURM commands now for study demo')
    assert f'\nif [ -t 2 ]; then echo {message} >&2; fi\n' in text
    path = tmp_path / 'slurm.sh'
    path.write_text(text)
    assert subprocess.run(['bash', '-n', str(path)], check=False).returncode == 0


def test_slurm_file_prints_nothing_without_a_tty_and_sourcing_returns_zero(tmp_path: Path) -> None:
    path = _install(folder=tmp_path)
    result = subprocess.run(
        ['bash', '-c', f'source {shlex.quote(str(path))}'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, '', '')
