"""install/paths.py: where a source checkout and a packaged install keep their
data, the directory SPLASH_DATA_DIR names for the models and the key of both,
and the runtime directory of the servers' locks, which it never moves, as a
program started in a given environment reads them."""

import importlib
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import launcher, paths

REPO = Path(__file__).resolve().parents[3]
READ = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from install import paths\n"
    "print(json.dumps({name: str(getattr(paths, name))"
    " for name in ('DATA', 'MODELS', 'RUNTIME', 'PIN_OWNERS')}))\n"
)


class PathsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # Resolved, as paths.py resolves the tree it is in.
        self.root = Path(temporary.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()

    def tree(self, packaged):
        """A tree of install/paths.py, a packaged install's or a checkout's."""
        tree = self.root / ("release" if packaged else "checkout")
        if not tree.exists():
            (tree / "install").mkdir(parents=True)
            shutil.copy(REPO / "install/paths.py", tree / "install/paths.py")
            if packaged:
                (tree / "release.json").write_text("{}")
        return tree

    def run_paths(self, packaged, data_dir=None):
        """paths.py as a program reads it whose HOME is the test's and whose
        SPLASH_DATA_DIR is `data_dir`, None leaving it out: none of this
        account's data, and none of the variable the tests run with."""
        environment = {"HOME": str(self.home)}
        if data_dir is not None:
            environment["SPLASH_DATA_DIR"] = data_dir
        return subprocess.run(
            [sys.executable, "-I", "-c", READ, str(self.tree(packaged))],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def paths(self, packaged, data_dir=None):
        result = self.run_paths(packaged, data_dir)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {name: Path(path) for name, path in json.loads(result.stdout).items()}

    def test_a_checkout_keeps_models_and_locks_in_its_tree(self):
        tree = self.tree(packaged=False)
        support = self.home / "Library/Application Support/Splash"
        for data_dir in (None, ""):
            with self.subTest(data_dir=data_dir):
                self.assertEqual(
                    self.paths(False, data_dir),
                    {
                        "DATA": support,
                        "MODELS": tree / "install/models",
                        "RUNTIME": tree / "build/runtime",
                        "PIN_OWNERS": support / "pin-owners",
                    },
                )

    def test_a_packaged_install_keeps_its_data_in_application_support(self):
        support = self.home / "Library/Application Support/Splash"
        for data_dir in (None, ""):
            with self.subTest(data_dir=data_dir):
                self.assertEqual(
                    self.paths(True, data_dir),
                    {
                        "DATA": support,
                        "MODELS": support / "models",
                        "RUNTIME": support / "runtime",
                        "PIN_OWNERS": support / "pin-owners",
                    },
                )

    def test_splash_data_dir_holds_the_models_and_key_not_the_runtime(self):
        # The servers' locks and serve records stay where they are without
        # it: every server, an upgrade and a build see them all; so do the
        # records of whose each Hub cache pin is, for every models root.
        nobody = Path(pwd.getpwnam("nobody").pw_dir)
        support = self.home / "Library/Application Support/Splash"
        runtime = {
            False: self.tree(packaged=False) / "build/runtime",
            True: support / "runtime",
        }
        for data_dir, named in (
            (str(self.root / "data"), self.root / "data"),
            ("~/data", self.home / "data"),
            ("~", self.home),
            ("~nobody/data", nobody / "data"),
        ):
            for packaged in (False, True):
                with self.subTest(data_dir=data_dir, packaged=packaged):
                    self.assertEqual(
                        self.paths(packaged, data_dir),
                        {
                            "DATA": named,
                            "MODELS": named / "models",
                            "RUNTIME": runtime[packaged],
                            "PIN_OWNERS": support / "pin-owners",
                        },
                    )

    def test_a_relative_splash_data_dir_is_refused(self):
        # Relative, it would move with each program's working directory; a
        # user without a home leaves it relative.
        for data_dir in ("data", "./data", "data/splash", "~nosuchuser-splash/x"):
            for packaged in (False, True):
                with self.subTest(data_dir=data_dir, packaged=packaged):
                    result = self.run_paths(packaged, data_dir)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(
                        result.stderr,
                        "error: SPLASH_DATA_DIR must be an absolute path, "
                        f"not {data_dir!r}\n",
                    )

    def test_splash_refuses_a_relative_splash_data_dir_before_anything(self):
        result = subprocess.run(
            [sys.executable, "-I", str(REPO / "install/launcher.py"), "--help"],
            env={**os.environ, "HOME": str(self.home), "SPLASH_DATA_DIR": "data"},
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "error: SPLASH_DATA_DIR must be an absolute path, not 'data'\n",
        )
        self.assertEqual(list(self.root.iterdir()), [self.home])


class LayoutTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_a_custom_data_directory_holds_the_data(self):
        layout = paths.layout(self.root / "data")
        data = (self.root / "data").absolute()
        self.assertEqual(layout.data, data)
        self.assertEqual(layout.models, data / "models")
        self.assertEqual(layout.hub_cache, data / "huggingface")
        self.assertEqual(layout.temporary, data / "tmp")
        with mock.patch.dict(
            os.environ,
            {paths.DATA_VARIABLE: str(self.root / "env"), "HOME": str(self.root)},
        ):
            self.assertEqual(paths.layout().data, self.root / "env")
            self.assertEqual(paths.layout("~/tilde").data, self.root / "tilde")
            self.assertEqual(paths.custom_data_dir(), self.root / "env")
        with mock.patch.dict(os.environ, {paths.DATA_VARIABLE: ""}):
            self.assertIsNone(paths.custom_data_dir())

    def test_the_default_layout_is_the_program_data_directory(self):
        with mock.patch.dict(os.environ, {paths.DATA_VARIABLE: ""}):
            self.assertEqual(paths.layout(), paths.Layout(paths.DATA, paths.MODELS))

    def test_upstream_and_junie_data_directories_keep_their_precedence(self):
        upstream = self.root / "upstream"
        legacy = self.root / "junie"
        explicit = self.root / "explicit"
        # A fresh process reads the upstream environment at import time;
        # Junie's CLI choice still overrides both environment variables.
        script = (
            "import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from install import paths\n"
            "from server import thinking\n"
            "thinking.load_thinking_key()\n"
            "print(json.dumps([str(paths.layout().models), "
            "str(paths.layout(sys.argv[2]).models), str(paths.RUNTIME), "
            "str(paths.PIN_OWNERS)]))\n"
        )
        for legacy_value in ("", str(legacy)):
            with self.subTest(legacy=legacy_value):
                result = subprocess.run(
                    [sys.executable, "-I", "-c", script, str(REPO), str(explicit)],
                    env={
                        **os.environ,
                        "HOME": str(self.root),
                        "SPLASH_DATA_DIR": str(upstream),
                        "SPLASH_DATA": legacy_value,
                    },
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                selected = legacy if legacy_value else upstream
                self.assertEqual(
                    json.loads(result.stdout),
                    [
                        str(selected / "models"),
                        str(explicit / "models"),
                        str(REPO / "build/runtime"),
                        str(
                            self.root / "Library/Application Support/Splash/pin-owners"
                        ),
                    ],
                )
                self.assertTrue((selected / "thinking.key").is_file())

    def test_the_environment_of_a_custom_data_directory_gathers_the_caches(self):
        layout = paths.layout(self.root / "data")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(launcher.data_environment(layout, custom=False), {})
            self.assertEqual(
                launcher.data_environment(layout, custom=True),
                {
                    paths.DATA_VARIABLE: str(layout.data),
                    "TMPDIR": str(layout.temporary),
                    "HF_HUB_CACHE": str(layout.hub_cache),
                },
            )
        # A Hub cache the user set explicitly stands.
        for variable in ("HF_HUB_CACHE", "HF_HOME"):
            with mock.patch.dict(os.environ, {variable: "/hf"}, clear=True):
                self.assertNotIn(
                    "HF_HUB_CACHE", launcher.data_environment(layout, custom=True)
                )

    def test_the_server_keeps_its_key_and_traces_under_the_data_directory(self):
        from server import crash_trace, thinking

        data = self.root / "data"
        # The trace directory is read at import; the default comes back after.
        self.addCleanup(importlib.reload, crash_trace)
        with mock.patch.dict(os.environ, {paths.DATA_VARIABLE: str(data)}):
            thinking.load_thinking_key()
            importlib.reload(crash_trace)
        self.assertTrue((data / "thinking.key").is_file())
        self.assertEqual(crash_trace.DEFAULT_TRACE_DIRECTORY, data / "logs" / "crash")


class ProgramTest(unittest.TestCase):
    def test_a_program_runs_under_python_or_as_the_frozen_servers_subcommand(self):
        arguments = ("-u", "-P", "-m", "server.server")
        with mock.patch.object(paths, "FROZEN", False):
            self.assertEqual(
                paths.program("server", *arguments), [str(paths.PYTHON), *arguments]
            )
        with (
            mock.patch.object(paths, "FROZEN", True),
            mock.patch.object(paths.sys, "executable", "/bundle/splash-server"),
        ):
            # Interpreter options have no place: the executable takes none.
            self.assertEqual(
                paths.program("server", *arguments),
                ["/bundle/splash-server", "server"],
            )


if __name__ == "__main__":
    unittest.main()
