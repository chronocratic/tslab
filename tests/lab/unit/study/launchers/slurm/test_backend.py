"""The behavior of the SLURM study backend."""

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
import json
import logging
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast, TYPE_CHECKING

import pytest

from tests.lab.unit.study.helpers import context, finish_run, jobs_of, no_sleep, submit_study
from tests.lab.unit.study.launchers.slurm.helpers import skip_query_waits
from tests.support.fake_slurm import FakeSlurm
from tslab.lab.cli.entrypoint import main
from tslab.lab.enums import AfterCondition, CheckStatus, JobFlag, JobPhase, LauncherKind
from tslab.lab.jobs.slurm import (
    FAILING_JOB_STATES,
    INTERRUPTING_JOB_STATES,
    QUEUED_JOB_STATES,
    RUNNING_JOB_STATES,
)
from tslab.lab.study import After, Study
from tslab.lab.study.commands.cancel import cancel
from tslab.lab.study.commands.resubmit import resubmit, run_one
from tslab.lab.study.context import Context, context_for, load_context, Selection
from tslab.lab.study.definition.loading import load_study
from tslab.lab.study.doctor import DoctorCheck
from tslab.lab.study.launchers.common.types import JobUsage, LaunchError, LaunchReport
import tslab.lab.study.launchers.slurm.backend as slurm_backend
from tslab.lab.study.launchers.slurm.backend import _phase_of, SlurmBackend
from tslab.lab.study.launchers.slurm.records import SlurmJobRecord
from tslab.lab.study.launchers.slurm.requeue_mode import RequeueMode
from tslab.lab.study.launchers.slurm.states import slurm_task_ids
from tslab.lab.study.machine.profile import MachineOverride
from tslab.lab.study.machine.tables import MachineProfileError
from tslab.lab.study.paths import study_folder
from tslab.lab.study.records import JobKind, submission_lock

if TYPE_CHECKING:
    from collections.abc import MutableMapping, Sequence

    from tslab.lab.study.plan import JobGroup


def _context(*, project: Path, fake: FakeSlurm) -> Context:
    fake.set_answers('squeue', [])
    return context(project=project, machine_file='cluster.toml')


@pytest.mark.parametrize(
    ('job_state', 'phase'),
    [
        *((state, JobPhase.QUEUED) for state in sorted(QUEUED_JOB_STATES)),
        *((state, JobPhase.RUNNING) for state in sorted(RUNNING_JOB_STATES)),
        *((state, JobPhase.INTERRUPTED) for state in sorted(INTERRUPTING_JOB_STATES)),
        *((state, JobPhase.FAILED) for state in sorted(FAILING_JOB_STATES)),
        ('COMPLETED', JobPhase.COMPLETED),
        ('UNRECOGNIZED', JobPhase.ENDED),
        (None, JobPhase.UNKNOWN),
    ],
)
def test_phase_of_maps_scheduler_states(*, job_state: str | None, phase: JobPhase) -> None:
    assert _phase_of(job_state=job_state) is phase


def test_job_states_returns_phases_and_read_only_mappings(
    *, project: Path, fake: FakeSlurm
) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '1000_0|RUNNING\n1000_1|PENDING\n'}])
    fake.set_answers('sacct', [{'exit': 0, 'stdout': '1000_2|COMPLETED\n1000_3|COMPLETED\n'}])

    states, cache = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=jobs_of(project=project), cache={}
    )

    assert states.known
    assert states.states == {
        '1000_0': 'RUNNING',
        '1000_1': 'PENDING',
        '1000_2': 'COMPLETED',
        '1000_3': 'COMPLETED',
    }
    assert states.phases == {
        '1000_0': JobPhase.RUNNING,
        '1000_1': JobPhase.QUEUED,
        '1000_2': JobPhase.COMPLETED,
        '1000_3': JobPhase.COMPLETED,
    }
    assert states.followup_live_job_ids == ()
    assert cache == {'1000_2': 'COMPLETED', '1000_3': 'COMPLETED'}
    with pytest.raises(TypeError):
        cast('MutableMapping[str, str]', states.states)['1000_0'] = 'FAILED'
    with pytest.raises(TypeError):
        cast('MutableMapping[str, JobPhase]', states.phases)['1000_0'] = JobPhase.FAILED


def test_job_states_reads_start_times_for_delayed_started_dependencies(
    *, project: Path, fake: FakeSlurm
) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    study = _chained_study(study=ctx.study)
    probe = replace(
        study.grids['probe'],
        after=(After(grid='g', condition=AfterCondition.STARTED, delay_minutes=30),),
    )
    study = replace(study, grids={**study.grids, 'probe': probe})
    fake.set_answers('squeue', [{'stdout': '1000_0|RUNNING\n'}, {'stdout': ''}])
    fake.set_answers(
        'sacct',
        [
            {'stdout': '1000_0|RUNNING\n'},
            {'stdout': ''},
            {'stdout': '1000_0|2026-11-10T12:00:00\n'},
        ],
    )

    states, _ = SlurmBackend().job_states(
        machine=ctx.machine, study=study, jobs=jobs_of(project=project), cache={}
    )

    assert states.start_times['1000_0'] > 0
    assert fake.calls('sacct')[-1][-1] == '--format=JobID,Start'


def test_job_states_gives_reasons_and_flags(*, project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': ''}])
    fake.set_answers(
        'sacct',
        [
            {
                'exit': 0,
                'stdout': (
                    '1000_0|TIMEOUT\n1000_1|PREEMPTED\n1000_2|COMPLETED\n'
                    '1000_3|CANCELLED by 12\n1000_4|NODE_FAIL\n1000_5|unknown\n'
                ),
            }
        ],
    )

    states, _ = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=jobs_of(project=project), cache={}
    )

    assert states.reasons == {
        '1000_0': 'SLURM TIMEOUT',
        '1000_1': 'SLURM PREEMPTED',
        '1000_2': 'SLURM COMPLETED',
        '1000_3': 'SLURM CANCELLED',
        '1000_4': 'SLURM NODE_FAIL',
    }
    assert states.flags == {
        '1000_0': frozenset({JobFlag.TIME_LIMIT}),
        '1000_1': frozenset({JobFlag.NOT_COUNTED}),
        '1000_3': frozenset({JobFlag.CANCELED}),
        '1000_4': frozenset({JobFlag.NOT_COUNTED}),
    }
    assert states.states['1000_5'] == 'unknown'


def _chained_study(*, study: Study) -> Study:
    """A second grid depending on every run of the toy grid."""
    downstream = replace(study.grids['g'], short_name='probe', after=(After(grid='g'),))
    return replace(study, grids={**study.grids, 'probe': downstream})


def test_job_states_flags_dependency_reasons(*, project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    chained_study = _chained_study(study=ctx.study)
    prior_squeue = len(fake.calls('squeue'))
    prior_sacct = len(fake.calls('sacct'))
    fake.set_answers(
        'squeue',
        [{'stdout': ''}] * prior_squeue
        + [{'stdout': '1000_0|PENDING\n'}, {'stdout': '1000_0|Dependency\n'}],
    )
    fake.set_answers(
        'sacct',
        [{'stdout': ''}] * prior_sacct
        + [{'stdout': '1000_1|CANCELLED by 0\n'}, {'stdout': '1000_1|DependencyNeverSatisfied\n'}],
    )

    states, _ = SlurmBackend().job_states(
        machine=ctx.machine, study=chained_study, jobs=jobs_of(project=project), cache={}
    )

    assert states.flags['1000_0'] == frozenset({JobFlag.DEPENDENCY_PENDING})
    assert states.flags['1000_1'] == frozenset({JobFlag.CANCELED, JobFlag.DEPENDENCY_NEVER})
    assert fake.calls('squeue')[-1][-1] == '--format=%i|%r'


def test_job_states_skips_cached_ended_jobs(*, project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '1000_0|RUNNING\n1000_1|PENDING\n'}])
    cache = {'1000_2': 'COMPLETED', '1000_3': 'COMPLETED'}

    states, new_cache = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=jobs_of(project=project), cache=cache
    )

    assert states.states == {
        '1000_0': 'RUNNING',
        '1000_1': 'PENDING',
        '1000_2': 'COMPLETED',
        '1000_3': 'COMPLETED',
    }
    assert new_cache == cache
    assert '1000_0,1000_1' in ' '.join(fake.calls('squeue')[-1])


def test_job_states_returns_unknown_when_scheduler_is_unavailable(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    cache = {'ended': 'COMPLETED'}
    monkeypatch.setattr(slurm_backend, 'slurm_available', lambda: False)

    states, new_cache = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=(), cache=cache
    )

    assert not states.known
    assert states.states == {}
    assert states.phases == {}
    assert new_cache is cache


def test_job_states_returns_unknown_after_scheduler_error(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_query_waits(monkeypatch=monkeypatch)
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    fake.set_answers('squeue', [{'exit': 1, 'stderr': 'squeue: cannot access scheduler'}])
    cache = {'ended': 'COMPLETED'}

    states, new_cache = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=jobs_of(project=project), cache=cache
    )

    assert not states.known
    assert new_cache is cache


def test_job_states_reports_live_followup_jobs(*, project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    ctx = _context(project=project, fake=fake)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '9000|PENDING\n'}])
    followup = SlurmJobRecord(
        kind=JobKind.FOLLOWUP,
        submission_id='f1',
        time='2026-01-01T00:00:00+00:00',
        launcher=LauncherKind.SLURM,
        job_id='9000',
        job_file=2,
        tasks=(),
    )

    states, _ = SlurmBackend().job_states(
        machine=ctx.machine, study=ctx.study, jobs=[*jobs_of(project=project), followup], cache={}
    )

    assert states.followup_live_job_ids == ('9000',)
    assert states.phases['9000'] is JobPhase.QUEUED


def test_resources_applies_grid_overrides(*, project: Path, fake: FakeSlurm) -> None:
    ctx = _context(project=project, fake=fake)
    override = MachineOverride(match={'grid': ('g',)}, slurm={'cpus_per_task': 4})
    backend = SlurmBackend()

    base = backend.resources(
        machine=ctx.machine, overrides=(), grid_name='g', values={}, local_cpus=1, environment={}
    )
    matched = backend.resources(
        machine=ctx.machine,
        overrides=(override,),
        grid_name='g',
        values={},
        local_cpus=1,
        environment={},
    )
    unmatched = backend.resources(
        machine=ctx.machine,
        overrides=(override,),
        grid_name='h',
        values={},
        local_cpus=1,
        environment={},
    )

    assert base.cpus == 1
    assert base.max_tasks_per_job == 1000
    assert base.describe() == 'partition=CHANGE_ME, time=00:10:00, cpus=1'
    assert matched.cpus == 4
    assert unmatched.cpus == 1


def test_resources_rejects_profile_without_slurm_table(*, project: Path, fake: FakeSlurm) -> None:
    ctx = _context(project=project, fake=fake)
    machine = replace(ctx.machine, slurm=None)

    with pytest.raises(MachineProfileError, match=r'a slurm launcher needs the \[slurm\] table'):
        SlurmBackend().resources(
            machine=machine, overrides=(), grid_name='g', values={}, local_cpus=1, environment={}
        )


def test_cancelable_job_ids_returns_live_runs(*, project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '1000_0|RUNNING\n1000_1|PENDING\n'}])
    fake.set_answers('sacct', [{'exit': 0, 'stdout': '1000_2|COMPLETED\n1000_3|COMPLETED\n'}])
    ctx = context(project=project, machine_file='cluster.toml')

    assert SlurmBackend().cancelable_job_ids(reports=ctx.reports) == ['1000_0', '1000_1']


def test_detach_rejects_slurm_machine(*, project: Path, fake: FakeSlurm) -> None:
    ctx = _context(project=project, fake=fake)

    with pytest.raises(
        ValueError, match='--detach is for local machines; SLURM jobs already run in the background'
    ):
        SlurmBackend().detach(context=ctx, arguments=(), wait_command='tslab')


def test_doctor_checks_reports_scheduler_commands(*, project: Path, fake: FakeSlurm) -> None:
    ctx = context(project=project, machine_file='cluster.toml')
    checks = SlurmBackend().doctor_checks(machine=ctx.machine)

    assert checks[0] == DoctorCheck(
        name='slurm', status=CheckStatus.OK, message='SLURM commands found'
    )
    assert [check.name for check in checks[1:]] == [
        'slurm-array',
        'slurm-partition',
        'slurm-max-batch-requeue',
        'slurm-accrue-always',
        'slurm-expedited-requeue',
    ]
    assert fake.calls('sbatch') == []


def test_doctor_checks_skip_the_cluster_when_the_commands_are_missing(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctx = context(project=project, machine_file='cluster.toml')
    empty_path = tmp_path / 'empty-bin'
    empty_path.mkdir()
    monkeypatch.setenv('PATH', str(empty_path))

    checks = SlurmBackend().doctor_checks(machine=ctx.machine)

    assert [check.name for check in checks] == ['slurm']
    assert checks[0].status == 'fail'


def test_launch_delegates_to_shared_launch(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    expected = LaunchReport(submitted=(), not_submitted=(), error=None)
    monkeypatch.setattr(slurm_backend, 'launch', lambda **_kwargs: expected)

    with submission_lock(study_folder=ctx.study_directory / '.study'):
        report = SlurmBackend().launch(
            context=ctx,
            groups=(),
            folder=ctx.study_directory / '.study',
            dry_run=False,
            start_delay_seconds=None,
            sleep=no_sleep,
            task_stream=None,
            environment={},
            pid=123,
            host='test-host',
            now=lambda: '2026-01-02T03:04:05+00:00',
        )

    assert report is expected


def test_launch_without_the_submission_lock_raises_before_any_sbatch(
    *, project: Path, fake: FakeSlurm
) -> None:
    ctx = _context(project=project, fake=fake)
    with pytest.raises(RuntimeError, match='must hold the submission lock'):
        SlurmBackend().launch(
            context=ctx,
            groups=(),
            folder=ctx.study_directory / '.study',
            dry_run=False,
            start_delay_seconds=None,
            sleep=no_sleep,
            task_stream=None,
            environment={},
            pid=123,
            host='test-host',
            now=lambda: '2026-01-02T03:04:05+00:00',
        )
    assert fake.calls('sbatch') == []


def test_after_submit_delegates_to_followup_queue(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    monkeypatch.setattr(
        'tslab.lab.study.launchers.slurm.followups.queue_followups', lambda **_kwargs: (7, ())
    )

    assert (
        SlurmBackend().after_submit(context=ctx, submitted=(), retry=lambda: 0, sleep=no_sleep) == 7
    )


def test_expected_starts_delegates_to_context(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    starts = {'1000_0': '2026-01-01T00:00:00'}
    monkeypatch.setattr(slurm_backend, 'expected_starts', lambda **_kwargs: starts)

    assert SlurmBackend().expected_starts(context=ctx) is starts


def test_usage_delegates_and_has_no_gpu_ids(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    usage: dict[str, JobUsage] = {}
    monkeypatch.setattr('tslab.lab.study.launchers.slurm.usage.usage', lambda **_kwargs: usage)

    returned_usage, gpu_ids = SlurmBackend().usage(context=ctx)

    assert returned_usage is usage
    assert gpu_ids == {}


def test_failure_usage_delegates_to_failures(
    *, project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(project=project, fake=fake)
    usage: dict[str, JobUsage] = {}
    monkeypatch.setattr(
        'tslab.lab.study.launchers.slurm.usage.failure_usage', lambda **_kwargs: usage
    )

    assert SlurmBackend().failure_usage(context=ctx, reports=()) is usage


def _context_with_live_runs(*, project: Path, fake: FakeSlurm) -> Context:
    submit_study(project=project)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '1000_0|RUNNING\n1000_1|PENDING\n'}])
    fake.set_answers('sacct', [{'exit': 0, 'stdout': '1000_2|COMPLETED\n1000_3|COMPLETED\n'}])
    return context(project=project, machine_file='cluster.toml')


def test_cancel_scancels_live_runs_only(project: Path, fake: FakeSlurm) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    code, canceled = cancel(context=ctx, dry_run=False)
    assert code == 0
    assert canceled == ['1000_0', '1000_1']
    assert fake.calls('scancel') == [['1000_0', '1000_1']]


def test_backend_cancel_raises_launch_error_on_scancel_failure(
    project: Path, fake: FakeSlurm
) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    fake.set_answers('scancel', [{'exit': 1, 'stderr': 'slurm_load_jobs error: Invalid job id'}])
    with pytest.raises(LaunchError, match='Invalid job id'):
        SlurmBackend().cancel(context=ctx, dry_run=False, signal=None)


def test_cancel_failure_logs_and_returns_error_code(
    project: Path, fake: FakeSlurm, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    fake.set_answers('scancel', [{'exit': 1, 'stderr': 'slurm_load_jobs error: Invalid job id'}])
    with caplog.at_level(logging.ERROR):
        code, canceled = cancel(context=ctx, dry_run=False)
    assert code == 1
    assert canceled == []
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_cancel_dry_run_calls_nothing(project: Path, fake: FakeSlurm) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    code, canceled = cancel(context=ctx, dry_run=True)
    assert code == 0
    assert canceled == ['1000_0', '1000_1']
    assert fake.calls('scancel') == []


def test_cancel_signal_signals_running_runs_only(project: Path, fake: FakeSlurm) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    code, ids = cancel(context=ctx, dry_run=False, signal='USR2')
    assert (code, ids) == (0, ['1000_0'])
    assert fake.calls('scancel') == [['--signal=USR2', '1000_0']]


def test_cancel_signal_skips_queued_runs_with_a_log(
    project: Path, fake: FakeSlurm, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    with caplog.at_level('INFO', logger='tslab.lab.study.launchers.slurm.backend'):
        cancel(context=ctx, dry_run=False, signal='USR2')
    assert 'skipped queued runs: 1000_1' in caplog.text


def test_cancel_signal_dry_run_calls_nothing(project: Path, fake: FakeSlurm) -> None:
    ctx = _context_with_live_runs(project=project, fake=fake)
    code, ids = cancel(context=ctx, dry_run=True, signal='USR2')
    assert (code, ids) == (0, ['1000_0'])
    assert fake.calls('scancel') == []


def test_cancel_signal_cli_json_has_signal(
    project: Path, fake: FakeSlurm, capsys: pytest.CaptureFixture[str]
) -> None:
    _context_with_live_runs(project=project, fake=fake)
    with pytest.raises(SystemExit) as raised:
        main(
            args=[
                'study',
                'cancel',
                'toy_studies:study',
                '--machine',
                'cluster.toml',
                '--signal',
                '--json',
            ]
        )
    document = json.loads(capsys.readouterr().out)
    assert raised.value.code == 0
    assert document['signal'] == 'USR2'
    assert document['canceled'] == ['1000_0']


def test_cancel_respects_only_selection(project: Path, fake: FakeSlurm) -> None:
    _context_with_live_runs(project=project, fake=fake)
    with pytest.raises(SystemExit) as raised:
        main(
            args=[
                'study',
                'cancel',
                'toy_studies:study',
                '--machine',
                'cluster.toml',
                '--only',
                'model=small',
            ]
        )
    assert raised.value.code == 0
    assert fake.calls('scancel') == [['1000_0', '1000_1']]


def test_cancel_json_shape(
    project: Path, fake: FakeSlurm, capsys: pytest.CaptureFixture[str]
) -> None:
    _context_with_live_runs(project=project, fake=fake)
    with pytest.raises(SystemExit) as raised:
        main(
            args=[
                'study',
                'cancel',
                'toy_studies:study',
                '--machine',
                'cluster.toml',
                '--dry-run',
                '--json',
            ]
        )
    document = json.loads(capsys.readouterr().out)
    assert raised.value.code == 0
    assert document == {
        'schema': 'tslab.study-cancel',
        'canceled': ['1000_0', '1000_1'],
        'dry_run': True,
        'signal': None,
        'exit_code': 0,
    }


def _query_ids(call: list[str]) -> list[str]:
    return call[call.index('--jobs') + 1].split(',')


def test_wait_stops_asking_slurm_about_ended_tasks(project: Path, fake: FakeSlurm) -> None:
    submit_study(project=project)
    ids = slurm_task_ids(jobs=jobs_of(project=project))
    first = '\n'.join(f'{item}|{"COMPLETED" if item == ids[0] else "RUNNING"}' for item in ids)
    second = '\n'.join(f'{item}|COMPLETED' for item in ids)
    prior = len(fake.calls('sacct'))
    fake.set_answers(
        'sacct', [{'stdout': first + '\n'}] * (prior + 1) + [{'stdout': second + '\n'}]
    )
    ended: dict[str, str] = {}
    for _ in range(2):
        load_context(
            reference='toy_studies:study',
            machine_path=project / 'cluster.toml',
            selection=Selection(),
            project_root=Path.cwd(),
            local_cpus=1,
            ended_states=ended,
            environment=os.environ,
        )
    queries = fake.calls('sacct')[prior:]
    assert _query_ids(queries[0]) == ids
    assert _query_ids(queries[1]) == ids[1:]
    assert ended == dict.fromkeys(ids, 'COMPLETED')


def test_failed_query_leaves_the_cache_unchanged(
    project: Path, fake: FakeSlurm, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_query_waits(monkeypatch=monkeypatch)
    submit_study(project=project)
    fake.set_answers('sacct', [{'exit': 1, 'stderr': 'down'}])
    ended: dict[str, str] = {}
    context_for(
        study=load_study(reference='toy_studies:study'),
        machine_path=project / 'cluster.toml',
        selection=Selection(),
        project_root=Path.cwd(),
        local_cpus=1,
        ended_states=ended,
        environment=os.environ,
    )
    assert ended == {}


def test_suggest_sizing_formats_time_and_memory() -> None:
    assert SlurmBackend().suggest_sizing(
        elapsed=timedelta(hours=2, minutes=24), peak_per_cpu=math.ceil(2 * 1024**3 * 1.2 / 2)
    ) == ('2:24:00', '1229M')
    assert SlurmBackend().suggest_sizing(elapsed=None, peak_per_cpu=None) == (None, None)


GPUTWO_MACHINE = """\
launcher = "slurm"
output_root = "{output_root}"

[slurm]
partition = "CHANGE_ME"
time = "00:10:00"
gpus = 2
"""


def _write_gpu_machine(*, project: Path) -> None:
    text = GPUTWO_MACHINE.format(output_root=(project / 'runs').as_posix())
    (project / 'gpus.toml').write_text(text)


def _one_run_context(*, project: Path, machine_file: str, only: tuple[str, ...]) -> Context:
    return load_context(
        reference='toy_studies:study',
        machine_path=project / machine_file,
        selection=Selection(only=only),
        project_root=Path.cwd(),
        local_cpus=1,
        environment=os.environ,
    )


def _process(*, code: int = 3) -> tuple[list[list[str]], Callable[[list[str]], int]]:
    calls: list[list[str]] = []

    def run_process(args: list[str]) -> int:
        calls.append(args)
        return code

    return calls, run_process


def test_run_one_says_one_process_for_multi_gpu_jobs(
    project: Path, fake: FakeSlurm, caplog: pytest.LogCaptureFixture
) -> None:
    _write_gpu_machine(project=project)
    submit_study(project=project, machine_file='gpus.toml')
    ctx = _one_run_context(
        project=project, machine_file='gpus.toml', only=('model=small', 'seed=1')
    )
    calls, process = _process()
    with caplog.at_level('INFO', logger='tslab.lab.study.launchers.slurm'):
        run_one(context=ctx, extra_args=None, run_process=process)
    assert 'study run starts one process; the job would start 2' in caplog.text
    assert len(calls) == 1
    assert calls[0][:2] == ['bash', '-c']


def _live_cancel_setup(*, project: Path, fake: FakeSlurm) -> None:
    """Task 0 queued and tasks 1 to 3 done, so only one run is live."""
    submit_study(project=project)
    fake.set_answers('squeue', [{'exit': 0, 'stdout': '1000_0|PENDING\n'}])
    fake.set_answers(
        'sacct', [{'exit': 0, 'stdout': '1000_1|COMPLETED\n1000_2|COMPLETED\n1000_3|COMPLETED\n'}]
    )
    for model, seed in (('small', 2), ('large', 1), ('large', 2)):
        finish_run(project=project, model=model, seed=seed)


def test_cancel_live_passes_only_live_job_ids(project: Path, fake: FakeSlurm) -> None:
    _live_cancel_setup(project=project, fake=fake)
    fake.set_answers('sacct', [{'exit': 0, 'stdout': '1000_1|TIMEOUT\n1000_2|COMPLETED\n'}])
    code = resubmit(
        context=context(project=project, machine_file='cluster.toml'),
        cancel_live=True,
        sleep=no_sleep,
    )
    assert code == 0
    # why: the timed out job already ended; scancel on an ended id would fail
    assert fake.calls('scancel') == [['1000_0']]


def test_after_stopped_submit_does_nothing(*, project: Path, fake: FakeSlurm) -> None:
    ctx = _context(project=project, fake=fake)
    folder = study_folder(machine=ctx.machine, study=ctx.study)

    SlurmBackend().after_stopped_submit(context=ctx, submitted=())

    assert not (folder / 'slurm.sh').exists()


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        ({'SlurmctldParameters': 'enable_expedited_requeue,foo'}, RequeueMode.EXPEDITE),
        ({'SlurmctldParameters': 'foo'}, RequeueMode.ENABLED),
        ({}, RequeueMode.ENABLED),
    ],
)
def test_expedite_only_when_cluster_allows(
    *,
    project: Path,
    fake: FakeSlurm,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, str],
    expected: RequeueMode,
) -> None:
    cluster = project / 'cluster.toml'
    cluster.write_text(cluster.read_text() + '\n[followup]\nchained_retry = "requeue"\n')
    ctx = _context(project=project, fake=fake)
    groups = cast('Sequence[JobGroup]', [SimpleNamespace(chained=True)])
    monkeypatch.setattr(slurm_backend, 'query_cluster_config', lambda: config)
    assert slurm_backend._requeue_mode(context=ctx, groups=groups) is expected  # noqa: SLF001


def test_small_signal_seconds_warns_for_requeue(
    *, project: Path, fake: FakeSlurm, caplog: pytest.LogCaptureFixture
) -> None:
    cluster = project / 'cluster.toml'
    cluster.write_text(cluster.read_text() + '\n[followup]\nchained_retry = "requeue"\n')
    ctx = _context(project=project, fake=fake)
    small = SimpleNamespace(chained=True, resources=SimpleNamespace(signal_seconds=30))
    big = SimpleNamespace(chained=True, resources=SimpleNamespace(signal_seconds=300))
    with caplog.at_level('WARNING'):
        slurm_backend._warn_small_signal(  # noqa: SLF001
            context=ctx, groups=cast('Sequence[JobGroup]', [small, big])
        )
    assert 'signal_seconds 30 is below 120' in caplog.text
    assert 'signal_seconds 300' not in caplog.text
