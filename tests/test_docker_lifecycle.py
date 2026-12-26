"""Docker environment setup and teardown with a fake container (no daemon needed)."""

import asyncio
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, ClassVar, Self

import pytest


pytest.importorskip("testcontainers")

from exxec import DockerExecutionEnvironment
from exxec.events import ProcessErrorEvent


class FakeContainer:
    """Stands in for testcontainers' DockerContainer; `exec` answers from `results`."""

    instances: ClassVar[list[FakeContainer]] = []
    results: ClassVar[list[Any]] = []

    def __init__(self, image: str) -> None:
        self.image = image
        self.started = False
        self.stopped = False
        self.execs: list[list[str]] = []
        FakeContainer.instances.append(self)

    def with_volume_mapping(self, *_args: Any) -> Self:
        return self

    def with_env(self, *_args: Any) -> Self:
        return self

    def with_kwargs(self, **_kwargs: Any) -> Self:
        return self

    def with_command(self, *_args: Any) -> Self:
        return self

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def get_container_id(self) -> str:
        if not self.started or self.stopped:
            msg = "Container is not started"
            raise RuntimeError(msg)
        return f"docker-id-{id(self)}"

    def exec(self, argv: list[str]) -> Any:
        self.execs.append(argv)
        result = FakeContainer.results.pop(0) if FakeContainer.results else 0
        if isinstance(result, BaseException):
            raise result
        return SimpleNamespace(exit_code=result, output=b"")


@pytest.fixture
def fake_container(monkeypatch: pytest.MonkeyPatch) -> type[FakeContainer]:
    import testcontainers.core.container

    FakeContainer.instances = []
    FakeContainer.results = []
    monkeypatch.setattr(testcontainers.core.container, "DockerContainer", FakeContainer)
    return FakeContainer


async def test_failed_setup_stops_the_container_and_removes_the_workdir(fake_container):
    fake_container.results = [RuntimeError("install broke")]
    env = DockerExecutionEnvironment(dependencies=["requests"])
    with pytest.raises(RuntimeError, match="install broke"):
        await env.__aenter__()
    assert fake_container.instances[0].stopped
    assert env.host_workdir is None or not Path(env.host_workdir).exists()


async def test_each_install_runs_even_if_an_earlier_one_fails(fake_container):
    fake_container.results = [1, 0]
    env = DockerExecutionEnvironment(dependencies=["requests"])
    env.server_info = SimpleNamespace(url="http://localhost:1")  # type: ignore[assignment]
    async with env:
        execs = fake_container.instances[0].execs
    installs = [argv for argv in execs if "install" in " ".join(argv)]
    assert len(installs) == 2  # noqa: PLR2004
    assert "requests" in " ".join(installs[1])


async def test_unwritable_script_is_a_failed_result_not_an_exception(fake_container, tmp_path):
    async with DockerExecutionEnvironment() as env:
        env.host_workdir = str(tmp_path / "missing")
        result = await env.execute("print(1)")
        assert not result.success
        events = [event async for event in env.stream_code("print(1)")]
        env.host_workdir = None  # nothing for __aexit__ to remove
    assert isinstance(events[-1], ProcessErrorEvent)


async def test_docker_sandbox_id_tracks_container_lifecycle(fake_container):
    env = DockerExecutionEnvironment()
    assert env.sandbox_id is None
    async with env:
        assert env.sandbox_id == fake_container.instances[0].get_container_id()
    assert env.sandbox_id is None


async def test_dependencies_are_installed_before_aenter_returns(fake_container):
    env = DockerExecutionEnvironment(dependencies=["requests", "rich"])
    async with env:
        # Installed by a blocking exec during setup, before the first command can run
        assert fake_container.instances[0].execs == [["pip", "install", "requests", "rich"]]


async def test_javascript_dependencies_use_npm(fake_container):
    env = DockerExecutionEnvironment(dependencies=["lodash"], language="javascript")
    async with env:
        assert fake_container.instances[0].execs == [["npm", "install", "lodash"]]


@pytest.mark.skipif(not hasattr(__import__("os"), "symlink"), reason="symlinks")
async def test_fs_does_not_follow_symlinks_out_of_the_shared_dir(tmp_path: Path) -> None:
    """Code in the container can plant symlinks in /workspace (the host directory).

    The environment's filesystem runs on the host: following such a link read (or
    overwrote) any host file the user can reach, outside the container.
    """
    shared = tmp_path / "workspace"
    (shared / "sub").mkdir(parents=True)
    (shared / "sub" / "ok.txt").write_text("inside")
    secret = tmp_path / "host_secret.txt"
    secret.write_text("HOST-ONLY")
    (shared / "leak").symlink_to(secret)
    (shared / "dirlink").symlink_to(tmp_path)
    (shared / "inner").symlink_to(shared / "sub")  # stays inside: fine

    env = DockerExecutionEnvironment()
    env.host_workdir = str(shared)
    fs = env.get_fs()
    assert await fs._cat_file("sub/ok.txt") == b"inside"
    assert await fs._cat_file("inner/ok.txt") == b"inside"
    with pytest.raises(PermissionError):
        await fs._cat_file("leak")
    with pytest.raises(PermissionError):
        await fs._pipe_file("leak", b"overwritten")
    with pytest.raises(PermissionError):
        await fs._cat_file("dirlink/host_secret.txt")
    with pytest.raises(PermissionError):
        await fs._pipe_file("dirlink/new.txt", b"x")
    assert secret.read_text() == "HOST-ONLY"
    assert not (tmp_path / "new.txt").exists()
    assert sorted(fs.ls("", detail=False)) == ["dirlink", "inner", "leak", "sub"]


async def test_commands_and_code_run_in_the_configured_directory(fake_container, monkeypatch):
    from exxec.docker_provider.process_handle import DockerProcessHandle

    starts: list[tuple[list[str], str]] = []

    async def start(_api: Any, _container: str, argv: list[str], *, cwd: str, **_: Any) -> Any:
        starts.append((argv, cwd))
        raise RuntimeError("not started")

    monkeypatch.setattr(DockerProcessHandle, "start", start)
    wrapped = SimpleNamespace(client=SimpleNamespace(api=None), id="x")
    monkeypatch.setattr(fake_container, "get_wrapped_container", lambda _: wrapped, raising=False)

    for cwd, directory in ((None, "/workspace"), ("/srv/app", "/srv/app"), ("a/", "/workspace/a")):
        starts.clear()
        async with DockerExecutionEnvironment(cwd=cwd) as env:
            assert fake_container.instances[-1].execs == ([["mkdir", "-p", directory]] * bool(cwd))
            await env.execute_command("pwd")
            await env.execute("print(1)")
            _ = [event async for event in env.stream_code("print(1)")]
            for sub in ("sub", "/etc"):
                with pytest.raises(RuntimeError, match="not started"):
                    await env.spawn("pwd", cwd=sub)
            assert list(Path(env.host_workdir or "").iterdir()) == []  # scripts are removed
        assert [start[1] for start in starts] == [directory] * 3 + [f"{directory}/sub", "/etc"]
        assert starts[1][0][1].startswith("/workspace/script-")
        assert " /workspace/script-" in starts[2][0][-1]


async def test_relative_file_paths_refer_to_the_configured_directory(fake_container):
    async with DockerExecutionEnvironment(cwd="/workspace/app") as env:
        workdir = Path(env.host_workdir or "")
        (workdir / "app").mkdir()  # what `mkdir -p` in the container does
        await env.set_file_content("data.txt", "x")
        assert (workdir / "app" / "data.txt").read_text() == "x"
        assert await env.get_file_content("data.txt") == b"x"
    async with DockerExecutionEnvironment(cwd="/srv/app") as env:
        with pytest.raises(ValueError, match="only /workspace is shared"):
            await env.set_file_content("data.txt", "x")


@pytest.mark.parametrize("cwd", [None, "app", "/srv/app"])
async def test_files_have_the_paths_they_have_in_the_container(fake_container, cwd):
    async with DockerExecutionEnvironment(cwd=cwd) as env:
        workdir = Path(env.host_workdir or "")
        await env.set_file_content("/workspace/data.txt", "x")
        assert (workdir / "data.txt").read_text() == "x"
        for path in ("/workspace/data.txt", "/data.txt"):
            assert await env.get_file_content(path) == b"x"
        fs = env.get_fs()
        assert await fs._ls("/workspace", detail=False) == ["data.txt"]
        assert await fs._cat_file("/workspace/data.txt") == b"x"
        (workdir / "workspace").mkdir()
        (workdir / "workspaces").mkdir()
        await env.set_file_content("/workspaces/a.txt", "x")
        assert (workdir / "workspaces" / "a.txt").exists()
        with pytest.raises((PermissionError, ValueError)):
            await env.get_file_content("/workspace/../data.txt")


@pytest.mark.parametrize("fails", [False, True])
async def test_cancelled_start_leaves_no_container(
    fake_container, monkeypatch: pytest.MonkeyPatch, fails: bool
):
    """The image is still being pulled, which can't be interrupted."""
    pulling, pulled, stopped = threading.Event(), threading.Event(), threading.Event()

    def start(self: FakeContainer) -> None:
        pulling.set()
        assert pulled.wait(20)
        self.started = True
        if fails:
            msg = "port in use"
            raise RuntimeError(msg)

    def stop(self: FakeContainer) -> None:
        self.stopped = self.started
        stopped.set()

    monkeypatch.setattr(fake_container, "start", start)
    monkeypatch.setattr(fake_container, "stop", stop)
    env = DockerExecutionEnvironment()
    entering = asyncio.create_task(env.__aenter__())
    assert await asyncio.to_thread(pulling.wait, 20)
    entering.cancel()
    with pytest.raises(asyncio.CancelledError):
        await entering
    pulled.set()
    assert await asyncio.to_thread(stopped.wait, 20)
    assert fake_container.instances[0].stopped
    assert env.container is None
