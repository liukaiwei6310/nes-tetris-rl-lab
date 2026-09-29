import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app import TetrisLabApp


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class AppCommandTests(unittest.TestCase):
    @staticmethod
    def app_for_tab(index):
        app = TetrisLabApp.__new__(TetrisLabApp)
        app.tabs = SimpleNamespace(select=lambda: "selected", index=lambda _: index)
        return app

    def test_visual_watch_builds_candidate_checkpoint_command(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "candidate.pt"
            checkpoint.touch()
            app = self.app_for_tab(6)
            app.watch_policy = Value("candidate")
            app.watch_environment = Value("Simulator")
            app.watch_checkpoint = Value(str(checkpoint))
            app.watch_episodes = Value("0")
            app.watch_pieces = Value("100")
            app.watch_delay = Value("0.05")
            app.watch_seed = Value("211")
            app.watch_rom = Value("")
            app.watch_rotation_table = Value("configs\\rotation_table.json")

            command = app._selected_command()

        self.assertEqual(
            command,
            [
                "watch_tetrisgym.py",
                "--policy",
                "candidate",
                "--episodes",
                "0",
                "--delay",
                "0.05",
                "--seed",
                "211",
                "--checkpoint",
                str(checkpoint),
            ],
        )

    def test_benchmark_routes_candidate_checkpoint_to_candidate_loader(self):
        app = self.app_for_tab(5)
        app.eval_seeds = Value("211 223")
        app.eval_steps = Value("500")
        app.eval_output = Value("artifacts\\eval\\test.csv")
        app.eval_reward = Value("clean")
        app.eval_checkpoint = Value("candidate.pt")
        app.eval_name = Value("candidate")
        app.eval_checkpoint_type = Value("Candidate scorer")

        command = app._selected_command()

        self.assertIn("--candidate-checkpoint", command)
        self.assertIn("candidate=candidate.pt", command)
        self.assertNotIn("--checkpoint", command)

    def test_nes_watch_uses_candidate_runner_and_legal_local_rom(self):
        with tempfile.TemporaryDirectory() as directory:
            rom = Path(directory) / "tetris.nes"
            checkpoint = Path(directory) / "candidate.pt"
            rotation_table = Path(directory) / "rotation.json"
            for path in (rom, checkpoint, rotation_table):
                path.touch()
            app = self.app_for_tab(6)
            app.watch_environment = Value("NES emulator")
            app.watch_policy = Value("candidate")
            app.watch_checkpoint = Value(str(checkpoint))
            app.watch_episodes = Value("3")
            app.watch_pieces = Value("50")
            app.watch_delay = Value("0.02")
            app.watch_seed = Value("211")
            app.watch_rom = Value(str(rom))
            app.watch_rotation_table = Value(str(rotation_table))

            command = app._selected_command()

        self.assertEqual(command[0], "watch_candidate_nes.py")
        self.assertIn("--rom", command)
        self.assertIn(str(rom), command)
        self.assertIn("--pieces", command)
        self.assertIn("50", command)
        self.assertIn("--checkpoint", command)
        self.assertIn(str(checkpoint), command)


if __name__ == "__main__":
    unittest.main()
