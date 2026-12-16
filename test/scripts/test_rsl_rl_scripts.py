# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Generic launch routing tests; the simulator and learning backend are not started."""

import ast
import builtins
import importlib.util
import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/reinforcement_learning/rsl_rl"
_SPEC = importlib.util.spec_from_file_location("_rsl_rl_cli_test", _SCRIPTS / "cli_args.py")
_CLI_ARGS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CLI_ARGS)


class _LaunchStopped(Exception):
    """Stop train/play immediately before the simulator would start."""


class TestRslRlScripts(unittest.TestCase):
    def launch(self, script, args, platform="win32", replay_entry="demo.task:replay_motion"):
        captured = {"imports": []}
        app = Mock()
        replay = Mock()
        resolve = Mock(return_value=replay)
        spec = Mock(return_value=SimpleNamespace(kwargs={"replay_entry_point": replay_entry}))

        class AppLauncher:
            @staticmethod
            def add_app_launcher_args(parser):
                parser.add_argument("--headless", action="store_true")
                parser.add_argument("--device", default=None)

            def __init__(self, options):
                captured.update(args=options, argv=sys.argv.copy())
                if script != "replay":
                    raise _LaunchStopped
                self.app = app

        original_import = builtins.__import__

        def import_module(name, *args, **kwargs):
            if name in ("tensordict", "isaaclab.app"):
                captured["imports"].append(name)
                return SimpleNamespace(AppLauncher=AppLauncher)
            if name == "gymnasium":
                return SimpleNamespace(spec=spec)
            if name == "isaaclab.utils.string":
                return SimpleNamespace(string_to_callable=resolve)
            if name in ("isaaclab_tasks", "isaaclab_parallel_transmission.tasks"):
                return SimpleNamespace()
            return original_import(name, *args, **kwargs)

        supplied = [str(_SCRIPTS / f"{script}.py"), *args]
        with patch.object(sys, "argv", supplied), patch.object(sys, "platform", platform):
            with patch.dict(sys.modules, {"cli_args": _CLI_ARGS}), patch("builtins.__import__", import_module):
                if script == "replay":
                    runpy.run_path(supplied[0], run_name="__main__")
                else:
                    with self.assertRaises(_LaunchStopped):
                        runpy.run_path(supplied[0], run_name="__main__")
        captured.update(app=app, replay=replay, resolve=resolve, spec=spec)
        return captured

    def test_no_task_named_launch_scripts(self):
        self.assertEqual(list(_SCRIPTS.glob("*schaeffler*.py")), [])
        for name in ("train", "play", "replay"):
            self.assertTrue((_SCRIPTS / f"{name}.py").is_file())
            self.assertNotIn("schaeffler", (_SCRIPTS / f"{name}.py").read_text(encoding="utf-8").lower())

    def test_windows_preload_precedes_app_import(self):
        for script in ("train", "play", "replay"):
            for platform in ("win32", "linux"):
                with self.subTest(script=script, platform=platform):
                    result = self.launch(script, ["--task", "Isaac-Demo-v0"], platform)
                    expected = ["tensordict", "isaaclab.app"] if platform == "win32" else ["isaaclab.app"]
                    self.assertEqual(result["imports"], expected)

    def test_train_and_play_keep_task_selection_and_hydra_overrides(self):
        for script in ("train", "play"):
            with self.subTest(script=script):
                result = self.launch(
                    script, ["--task=Isaac-Demo-v0", "--num_envs", "3", "--headless", "agent.device=cpu"]
                )
                self.assertEqual(result["args"].task, "Isaac-Demo-v0")
                self.assertEqual(result["args"].num_envs, 3)
                self.assertEqual(result["argv"][1:], ["agent.device=cpu"])
                defaults = self.launch(script, [])
                self.assertIsNone(defaults["args"].task)
                self.assertIsNone(defaults["args"].num_envs)

    def test_play_loads_checkpoint_on_selected_agent_device(self):
        path = _SCRIPTS / "play.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        load_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "runner"
            and node.func.attr == "load"
        ]
        self.assertEqual(len(load_calls), 1)
        load = compile(ast.Expression(load_calls[0]), str(path), "eval")
        for device in ("cpu", "cuda:0", "cuda:1"):
            with self.subTest(device=device):
                runner = Mock()
                eval(
                    load,
                    {
                        "runner": runner,
                        "resume_path": "checkpoint.pt",
                        "agent_cfg": SimpleNamespace(device=device),
                    },
                )
                runner.load.assert_called_once_with("checkpoint.pt", map_location=device)

    def test_replay_dispatches_through_task_registration(self):
        result = self.launch("replay", ["--task", "Isaac-Demo-v0", "--headless", "--loops", "1"])
        result["spec"].assert_called_once_with("Isaac-Demo-v0")
        result["resolve"].assert_called_once_with("demo.task:replay_motion")
        result["replay"].assert_called_once_with(result["app"], result["args"])
        result["app"].close.assert_called_once_with()
        self.assertIsNone(result["args"].motion_file)
        self.assertEqual(result["args"].loops, 1)

    def test_replay_preserves_motion_options(self):
        result = self.launch(
            "replay",
            [
                "--task",
                "Isaac-Demo-v0",
                "--motion-file",
                "C:/data/my motion.json",
                "--clip-index",
                "2",
                "--full-clip",
                "--speed",
                "0.5",
                "--device",
                "cpu",
            ],
        )
        self.assertEqual(str(result["args"].motion_file), str(Path("C:/data/my motion.json")))
        self.assertEqual(result["args"].clip_index, 2)
        self.assertTrue(result["args"].full_clip)
        self.assertEqual(result["args"].speed, 0.5)
        self.assertEqual(result["args"].device, "cpu")

    def test_replay_rejects_tasks_without_replay(self):
        with self.assertRaisesRegex(ValueError, "replay_entry_point"):
            self.launch("replay", ["--task", "Isaac-Demo-v0"], replay_entry=None)

    def test_replay_validates_cli(self):
        for args in ([], ["--loops", "-1"], ["--speed", "0"], ["--speed", "nan"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.launch("replay", ["--task", "Isaac-Demo-v0", *args] if args else [])
                self.assertEqual(error.exception.code, 2)

    def test_help_does_not_start_simulator(self):
        for script in ("train", "play", "replay"):
            with self.subTest(script=script), redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.launch(script, ["--help"])
                self.assertEqual(error.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
