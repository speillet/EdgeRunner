"""Exercise the actual cluster shell blocks without SLURM or conda, between temporary folders."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("fail_copy", [False, True])
def test_staging_propagates_background_copy_failure(tmp_path: Path, fail_copy: bool) -> None:
    script = Path(__file__).resolve().parents[1] / "sbatch/stage_data.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rsync = fake_bin / "rsync"
    rsync.write_text(
        '#!/bin/bash\nfor arg in "$@"; do\n'
        '  if [[ "$arg" == --files-from=* ]]; then\n'
        '    cat "${arg#--files-from=}" >> "$COPIED"\n'
        '    if [ "$FAIL_COPY" = 1 ] && [[ "$arg" == *_aa ]]; then exit 23; fi\n'
        "  fi\ndone\n"
    )
    rsync.chmod(0o755)
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("".join(f"tile_{i}.tif\n" for i in range(16)))
    (tmp_path / "store/bdtopo/bretagne/troncon/dept=35").mkdir(parents=True)
    copied = tmp_path / "copied.txt"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "DS": str(tmp_path / "store"),
        "NVME": str(tmp_path / "nvme"),
        "INDEX_DIR": str(tmp_path / "index"),
        "CKPT": "sam.pth",
        "TILES": str(tiles),
        "SLURM_JOB_ID": f"edgerunner_test_{os.getpid()}_{int(fail_copy)}",
        "COPIED": str(copied),
        "FAIL_COPY": str(int(fail_copy)),
        "BDTOPO_REGIONS": "bretagne",
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert (result.returncode != 0) == fail_copy, result.stderr
    assert sorted(copied.read_text().splitlines()) == sorted(tiles.read_text().splitlines())
    assert ("COG staging failed" in result.stderr) == fail_copy
    assert not list(Path("/tmp").glob(f"samroad_{env['SLURM_JOB_ID']}_*"))


def test_staging_copies_only_the_protocol_regions(tmp_path: Path) -> None:
    """troncon/ holds the files of bretagne and annot_depts alone, both copies of a partition they
    share (dept=00), and nothing left by a re-export or by a region dropped from the list."""
    script = Path(__file__).resolve().parents[1] / "sbatch/stage_data.sh"
    store, nvme, tiles = tmp_path / "store", tmp_path / "nvme", tmp_path / "tiles.txt"
    for d in ("index", "cog", "checkpoints"):
        (store / d).mkdir(parents=True)
    (store / "checkpoints/sam.pth").touch()
    tiles.touch()  # no COG: only the BD TOPO is checked here

    def part(region: str, dept: str) -> Path:
        p = store / "bdtopo" / region / "troncon" / f"dept={dept}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def stage(**extra: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        env = {
            **{k: v for k, v in os.environ.items() if k != "BDTOPO_REGIONS"},
            "DS": str(store),
            "NVME": str(nvme),
            "INDEX_DIR": str(store / "index"),
            "CKPT": "sam.pth",
            "TILES": str(tiles),
            "SLURM_JOB_ID": f"edgerunner_test_{os.getpid()}_bdtopo",
            **extra,
        }
        result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        troncon = nvme / "bdtopo/troncon"
        return result, sorted(p.relative_to(troncon).as_posix() for p in troncon.rglob("*.parquet"))

    (part("bretagne", "35") / "data_0.parquet").write_text("ille-et-vilaine")
    (part("bretagne", "00") / "data_0.parquet").write_text("bretagne, no department")
    (part("annot_depts", "00") / "data_0.parquet").write_text("east, no department")
    (part("annot_depts", "04") / "data_0.parquet").write_text("alpes")
    (part("france_annot", "00") / "data_0.parquet").write_text("other export")
    (part("pseudo_m75", "04") / "data_0.parquet").write_text("other export")
    result, files = stage()
    assert result.returncode == 0, result.stderr
    assert files == [
        "dept=00/annot_depts__data_0.parquet",
        "dept=00/bretagne__data_0.parquet",
        "dept=04/annot_depts__data_0.parquet",
        "dept=35/bretagne__data_0.parquet",
    ]
    shared = nvme / "bdtopo/troncon/dept=00"
    assert (shared / "bretagne__data_0.parquet").read_text() == "bretagne, no department"
    assert (shared / "annot_depts__data_0.parquet").read_text() == "east, no department"

    (part("bretagne", "35") / "data_0.parquet").unlink()  # re-exported under another name
    (part("bretagne", "35") / "part-00000.parquet").write_text("new export")
    result, files = stage(BDTOPO_REGIONS="bretagne")
    assert result.returncode == 0, result.stderr
    assert files == ["dept=00/bretagne__data_0.parquet", "dept=35/bretagne__part-00000.parquet"]
    assert [p.name for p in (nvme / "bdtopo/regions").iterdir()] == ["bretagne"]
    assert not list((nvme / "bdtopo").glob("troncon.*"))

    result, files = stage(BDTOPO_REGIONS="bretagne bretgane")  # a typo stops before any change
    assert result.returncode == 1
    assert "no BD TOPO partition in" in result.stderr and "bretgane" in result.stderr
    assert files == ["dept=00/bretagne__data_0.parquet", "dept=35/bretagne__part-00000.parquet"]


@pytest.mark.parametrize("stale", [False, True])
def test_jobs_refuse_a_conda_env_built_from_other_pins(tmp_path: Path, stale: bool) -> None:
    repo = Path(__file__).resolve().parents[1]
    conda_env = tmp_path / "env"
    conda_env.mkdir()
    pins = (repo / "sbatch/requirements.txt").read_text()
    (conda_env / "edgerunner-requirements.txt").write_text(pins + ("torch==0\n" if stale else ""))
    env = {
        **os.environ,
        "SLURM_SUBMIT_DIR": str(repo),
        "SLURM_JOB_ID": "1",
        "SLURM_JOB_NAME": "test",
        "SLURM_JOB_NODELIST": "node",
        "DS": str(tmp_path / "store"),  # no SAM checkpoint: an accepted env stops at that check
        "CONDA_ENV": str(conda_env),
        "CLEARML": "0",
    }
    result = subprocess.run(
        ["bash", "-c", "source sbatch/common.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert result.returncode == 1, result.stderr
    assert ("missing or stale: bash sbatch/setup_env.sh" in result.stdout) == stale
    assert ("checkpoints/sam_vit_b_01ec64.pth" in result.stdout) != stale


@pytest.mark.parametrize("clearml", ["", "0"])
def test_jobs_reach_the_clearml_hosts_without_the_proxy(tmp_path: Path, clearml: str) -> None:
    """common.sh puts the ClearML hosts in no_proxy; an unset files host must not fail it."""
    repo = Path(__file__).resolve().parents[1]
    conda_env = tmp_path / "env"
    conda_env.mkdir()
    pins = (repo / "sbatch/requirements.txt").read_bytes()
    (conda_env / "edgerunner-requirements.txt").write_bytes(pins)
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("CLEARML")},
        "SLURM_SUBMIT_DIR": str(repo),
        "SLURM_JOB_ID": "1",
        "SLURM_JOB_NAME": "test",
        "SLURM_JOB_NODELIST": "node",
        "DS": str(tmp_path / "store"),  # no SAM checkpoint: common.sh stops after the proxy
        "CONDA_ENV": str(conda_env),
        "CLEARML": clearml,
        "CLEARML_API_HOST": "https://api.clearml.example:8008",
        "CLEARML_WEB_HOST": "https://app.clearml.example",
        "no_proxy": "localhost",
    }
    result = subprocess.run(
        ["bash", "-c", "trap 'echo \"no_proxy=$no_proxy\"' EXIT; source sbatch/common.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert "checkpoints/sam_vit_b_01ec64.pth" in result.stdout, result.stderr  # went past it
    hosts = "api.clearml.example,app.clearml.example,"
    expected = "localhost" if clearml == "0" else hosts + "localhost"
    assert f"no_proxy={expected}\n" in result.stdout


def test_submit_refuses_to_sync_into_a_foreign_directory(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    foreign = tmp_path / "store"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("precious")
    result = subprocess.run(
        ["bash", str(repo / "sbatch/submit.sh"), "smoke"],
        env={**os.environ, "CODE": str(foreign)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "not a copy of EdgeRunner" in result.stderr
    assert [p.name for p in foreign.iterdir()] == ["keep.txt"]


# what rsync prints on the store for a new commit (2026-12-15): chmod refused, content copied
REFUSED = (
    'rsync: [generator] failed to set permissions on "{code}/.git/objects/4d": '
    "Operation not permitted (1)\n"
    'rsync: [receiver] failed to set permissions on "{code}/.git/objects/4d/.68aa71.q6elfw": '
    "Operation not permitted (1)\n"
    "rsync error: some files/attrs were not transferred (see previous errors) (code 23) at "
    "main.c(1381) [sender=3.2.8]\n"
)
NO_SPACE = 'rsync: [receiver] write failed on "{code}/src/a.py": No space left on device (28)\n'


@pytest.mark.parametrize(
    ("rc", "errors", "submitted"),
    [
        (0, "", True),
        (23, REFUSED, True),
        (23, NO_SPACE + REFUSED, False),
        (12, "rsync error: error in rsync protocol data stream (code 12)\n", False),
    ],
)
def test_submit_tolerates_only_refused_attributes(
    tmp_path: Path, rc: int, errors: str, submitted: bool
) -> None:
    """Code 23 of rsync submits only when every error is a refused chmod or utime."""
    repo = Path(__file__).resolve().parents[1]
    clone = tmp_path / "clone"  # submit.sh relinks the logs/ of its clone: not the real one
    (clone / "sbatch").mkdir(parents=True)
    shutil.copy(repo / "sbatch/submit.sh", clone / "sbatch")
    (clone / "sbatch/smoke.slurm").touch()
    for f in ("graph_utils.py", "dataset.py"):
        (clone / "third_party/sam_road" / f).parent.mkdir(parents=True, exist_ok=True)
        (clone / "third_party/sam_road" / f).touch()
    (clone / ".gitignore").write_text("/logs\n")
    code, fake_bin, calls = tmp_path / "store", tmp_path / "bin", tmp_path / "sbatch.txt"
    fake_bin.mkdir()
    (fake_bin / "rsync").write_text(f'#!/bin/bash\nprintf %s "$RSYNC_ERRORS" >&2\nexit {rc}\n')
    (fake_bin / "sbatch").write_text('#!/bin/bash\necho "$PWD $*" > "$CALLS"\n')
    for exe in fake_bin.iterdir():
        exe.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CODE": str(code),
        "RSYNC_ERRORS": errors.format(code=code),
        "CALLS": str(calls),
    }
    result = subprocess.run(
        ["bash", str(clone / "sbatch/submit.sh"), "smoke", "seed=7"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if submitted else rc), result.stderr
    if submitted:
        assert calls.read_text().split() == [str(code), "sbatch/smoke.slurm", "seed=7"]
    else:
        assert not calls.exists() and "nothing submitted" in result.stderr
    tolerated = rc == 23 and submitted
    assert ("attributes of 2 new files" in result.stderr) == tolerated
    assert ("failed to set permissions" in result.stderr) == (rc == 23 and not submitted)
    assert ("No space left" in result.stderr) == ("No space left" in errors)


def test_job_overrides_compose_with_the_data_config() -> None:
    """A key of ARGS (sbatch/common.sh) missing from configs/data.yaml would only fail on the
    cluster, at the start of the job: compose them here."""
    from hydra import compose, initialize_config_dir

    repo = Path(__file__).resolve().parents[1]
    args = subprocess.run(
        ["bash", "-c", 'eval "$(grep "^ARGS=" sbatch/common.sh)"; printf "%s\\n" "${ARGS[@]}"'],
        cwd=repo,
        env={**os.environ, "NVME": "/nvme"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert args and args[0] == "data_root=/nvme"
    with initialize_config_dir(str(repo / "configs"), version_base="1.3"):
        cfg = compose("data", overrides=[*args, "seed=7"])
    assert cfg.data_root == "/nvme" and cfg.seed == 7


def test_jobs_read_the_commit_of_a_copy_with_cifs_modes(tmp_path: Path) -> None:
    """On the store every file shows as 755: the git settings of sbatch/common.sh keep the copy
    clean, so a run records its commit without "-dirty" (safe.directory needs another owner)."""
    repo = Path(__file__).resolve().parents[1]
    copy = tmp_path / "copy"
    copy.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(copy)]
    subprocess.run([*git, "init", "-q"], check=True)
    (copy / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "a.py"], check=True)
    subprocess.run([*git, "commit", "-qm", "a"], check=True)
    (copy / "a.py").chmod(0o755)
    block = subprocess.run(
        ["sed", "-n", "/^# git on the nodes/,/GIT_CONFIG_VALUE_2=false/p", "sbatch/common.sh"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "GIT_CONFIG_COUNT=3" in block
    status = subprocess.run(
        ["bash", "-c", f"{block}\ngit status --porcelain --untracked-files=no"],
        cwd=copy,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout == ""
