"""Desktop control panel for placement-model training and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS = "211 223 227 229 233 239 241 251 257 263"


class TetrisLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("NES Tetris Lab")
        self.root.geometry("1080x760")
        self.root.minsize(900, 620)
        self.output_queue = queue.Queue()
        self.process = None
        self._build_ui()
        self.root.after(100, self._drain_output)

    def _build_ui(self):
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Hint.TLabel", foreground="#5c6670")
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 10, "bold"))

        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="NES Tetris Lab", style="Title.TLabel").pack(
            side="left"
        )
        self.status = tk.StringVar(value="Ready")
        ttk.Label(header, textvariable=self.status).pack(side="right")

        body = ttk.Panedwindow(outer, orient="horizontal")
        body.pack(fill="both", expand=True)
        controls = ttk.Frame(body, width=440)
        log_panel = ttk.Frame(body)
        body.add(controls, weight=2)
        body.add(log_panel, weight=3)

        self.tabs = ttk.Notebook(controls)
        self.tabs.pack(fill="both", expand=True)
        self._build_dqn_tab()
        self._build_imitation_tab()
        self._build_dagger_tab()
        self._build_candidate_tab()
        self._build_nes_tab()
        self._build_eval_tab()
        self._build_watch_tab()

        actions = ttk.Frame(controls)
        actions.pack(fill="x", pady=(10, 0))
        self.start_button = ttk.Button(
            actions, text="Start selected run", command=self._start_selected
        )
        self.start_button.pack(side="left", fill="x", expand=True)
        self.stop_button = ttk.Button(
            actions, text="Stop", command=self._stop_process, state="disabled"
        )
        self.stop_button.pack(side="left", padx=(8, 0))

        ttk.Label(log_panel, text="Run output", style="Section.TLabelframe.Label").pack(
            anchor="w", pady=(0, 6)
        )
        self.log = tk.Text(
            log_panel,
            wrap="word",
            state="disabled",
            font=("Consolas", 9),
            background="#101820",
            foreground="#dce6ee",
            insertbackground="white",
            padx=10,
            pady=8,
        )
        self.log.pack(fill="both", expand=True)
        log_scroll = ttk.Scrollbar(log_panel, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=log_scroll.set)
        log_scroll.place(relx=1, rely=0, relheight=1, anchor="ne")

    def _make_tab(self, title):
        tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(tab, text=title)
        return tab

    def _field(self, parent, label, variable, row, width=28):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=5)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="ew", pady=5, padx=(8, 0))
        parent.columnconfigure(1, weight=1)
        return entry

    def _build_dqn_tab(self):
        tab = self._make_tab("Train DQN")
        self.dqn_name = tk.StringVar(value="placement_experiment")
        self.dqn_steps = tk.StringVar(value="100000")
        self.dqn_seed = tk.StringVar(value="7")
        self.dqn_seeds = tk.StringVar(value="17 29 41 53 67 71")
        self.dqn_reward = tk.StringVar(value="clean")
        self.dqn_init = tk.StringVar()
        self.dqn_validation_cap = tk.StringVar(value="500")
        for row, (label, value) in enumerate(
            (
                ("Run name", self.dqn_name),
                ("Training placements", self.dqn_steps),
                ("Random seed", self.dqn_seed),
                ("Validation seeds", self.dqn_seeds),
            )
        ):
            self._field(tab, label, value, row)
        ttk.Label(tab, text="Reward ablation").grid(row=4, column=0, sticky="w", pady=5)
        ttk.Combobox(
            tab,
            textvariable=self.dqn_reward,
            values=("clean", "none", "tetris"),
            state="readonly",
        ).grid(row=4, column=1, sticky="ew", pady=5, padx=(8, 0))
        self._field(tab, "Validation max placements", self.dqn_validation_cap, 5)
        ttk.Label(tab, text="Initialize from checkpoint").grid(
            row=6, column=0, sticky="w", pady=5
        )
        ttk.Entry(tab, textvariable=self.dqn_init).grid(
            row=6, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(self.dqn_init, "PyTorch checkpoints", "*.pt"),
        ).grid(row=6, column=2, padx=(6, 0))
        ttk.Label(
            tab,
            text="Validates on fixed seeds and saves the best checkpoint as well as the final one.",
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_imitation_tab(self):
        tab = self._make_tab("Planner imitation")
        self.imit_steps = tk.StringVar(value="20000")
        self.imit_validation = tk.StringVar(value="5000")
        self.imit_epochs = tk.StringVar(value="8")
        self.imit_seed = tk.StringVar(value="17")
        self.imit_validation_seed = tk.StringVar(value="10000")
        self.imit_high_weight = tk.StringVar(value="0.5")
        self.imit_clear_weight = tk.StringVar(value="0.5")
        self.imit_output = tk.StringVar(
            value="artifacts\\checkpoints\\planner_bc.pt"
        )
        fields = (
            ("Training examples", self.imit_steps),
            ("Held-out examples", self.imit_validation),
            ("Epochs", self.imit_epochs),
            ("Training seed", self.imit_seed),
            ("Held-out seed", self.imit_validation_seed),
            ("High-stack weight", self.imit_high_weight),
            ("Line-clear weight", self.imit_clear_weight),
        )
        for row, (label, value) in enumerate(fields):
            self._field(tab, label, value, row)
        ttk.Label(tab, text="Checkpoint output").grid(
            row=7, column=0, sticky="w", pady=5
        )
        ttk.Entry(tab, textvariable=self.imit_output).grid(
            row=7, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Label(
            tab,
            text="Reports held-out imitation accuracy by stack height, piece, legal-action count, and line-clear states.",
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=8, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_eval_tab(self):
        tab = self._make_tab("Benchmark")
        self.eval_checkpoint = tk.StringVar()
        self.eval_name = tk.StringVar(value="candidate")
        self.eval_checkpoint_type = tk.StringVar(value="DQN")
        self.eval_seeds = tk.StringVar(value=DEFAULT_SEEDS)
        self.eval_steps = tk.StringVar(value="2000")
        self.eval_output = tk.StringVar(value="artifacts\\eval\\benchmark.csv")
        self.eval_reward = tk.StringVar(value="clean")
        ttk.Label(tab, text="Checkpoint type").grid(
            row=0, column=0, sticky="w", pady=5
        )
        ttk.Combobox(
            tab,
            textvariable=self.eval_checkpoint_type,
            values=("DQN", "Candidate scorer"),
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", pady=5, padx=(8, 0))
        ttk.Label(tab, text="Checkpoint").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(tab, textvariable=self.eval_checkpoint).grid(
            row=1, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.eval_checkpoint, "PyTorch checkpoints", "*.pt"
            ),
        ).grid(row=1, column=2, padx=(6, 0))
        self._field(tab, "Policy label", self.eval_name, 2)
        self._field(tab, "Fixed evaluation seeds", self.eval_seeds, 3)
        self._field(tab, "Max placements per game", self.eval_steps, 4)
        ttk.Label(tab, text="Reward ablation").grid(row=5, column=0, sticky="w", pady=5)
        ttk.Combobox(
            tab,
            textvariable=self.eval_reward,
            values=("clean", "none", "tetris"),
            state="readonly",
        ).grid(row=5, column=1, sticky="ew", pady=5, padx=(8, 0))
        ttk.Label(tab, text="CSV output").grid(row=6, column=0, sticky="w", pady=5)
        ttk.Entry(tab, textvariable=self.eval_output).grid(
            row=6, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Label(
            tab,
            text="Every run includes random, heuristic, and lookahead-planner baselines. Uses the same seed for every policy and reports paired results.",
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_watch_tab(self):
        tab = self._make_tab("Visual watch")
        self.watch_policy = tk.StringVar(value="candidate")
        self.watch_environment = tk.StringVar(value="Simulator")
        self.watch_checkpoint = tk.StringVar(
            value="artifacts\\checkpoints\\candidate_ranker_seed17_large.pt"
        )
        self.watch_episodes = tk.StringVar(value="3")
        self.watch_pieces = tk.StringVar(value="100")
        self.watch_delay = tk.StringVar(value="0.08")
        self.watch_seed = tk.StringVar(value="211")
        self.watch_rom = tk.StringVar()
        self.watch_rotation_table = tk.StringVar(
            value="configs\\rotation_table.json"
        )
        ttk.Label(tab, text="Environment").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Combobox(
            tab,
            textvariable=self.watch_environment,
            values=("Simulator", "NES emulator"),
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", pady=5, padx=(8, 0))
        ttk.Combobox(
            tab,
            textvariable=self.watch_policy,
            values=("planner", "dqn", "candidate"),
            state="readonly",
        ).grid(row=1, column=1, sticky="ew", pady=5, padx=(8, 0))
        ttk.Label(tab, text="Policy").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Label(tab, text="Checkpoint").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Entry(tab, textvariable=self.watch_checkpoint).grid(
            row=2, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.watch_checkpoint, "PyTorch checkpoints", "*.pt"
            ),
        ).grid(row=2, column=2, padx=(6, 0))
        self._field(tab, "Episodes (0 = continuous)", self.watch_episodes, 3)
        self._field(tab, "NES placements", self.watch_pieces, 4)
        self._field(tab, "Frame delay (seconds)", self.watch_delay, 5)
        self._field(tab, "Simulator seed", self.watch_seed, 6)
        ttk.Label(tab, text="NES ROM").grid(row=7, column=0, sticky="w", pady=5)
        ttk.Entry(tab, textvariable=self.watch_rom).grid(
            row=7, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.watch_rom, "NES ROM files", "*.nes"
            ),
        ).grid(row=7, column=2, padx=(6, 0))
        ttk.Label(tab, text="Rotation table").grid(
            row=8, column=0, sticky="w", pady=5
        )
        ttk.Entry(tab, textvariable=self.watch_rotation_table).grid(
            row=8, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.watch_rotation_table, "JSON rotation tables", "*.json"
            ),
        ).grid(row=8, column=2, padx=(6, 0))
        ttk.Label(
            tab,
            text=(
                "Opens a separate animated board window. Use Stop to close the "
                "watcher; the selected policy and seed can also be compared in "
                "the Benchmark tab."
            ),
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=9, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_dagger_tab(self):
        tab = self._make_tab("DAgger")
        self.dagger_examples = tk.StringVar(value="20000")
        self.dagger_rollouts = tk.StringVar(value="5000")
        self.dagger_iterations = tk.StringVar(value="3")
        self.dagger_epochs = tk.StringVar(value="4")
        self.dagger_validation_games = tk.StringVar(value="10")
        self.dagger_seed = tk.StringVar(value="17")
        self.dagger_validation_seed = tk.StringVar(value="10000")
        self.dagger_high_weight = tk.StringVar(value="0.0")
        self.dagger_line_weight = tk.StringVar(value="0.0")
        self.dagger_output = tk.StringVar(
            value="artifacts\\checkpoints\\planner_dagger.pt"
        )
        for row, (label, value) in enumerate(
            (
                ("Initial expert examples", self.dagger_examples),
                ("Learner rollout examples / round", self.dagger_rollouts),
                ("Correction rounds", self.dagger_iterations),
                ("Epochs / round", self.dagger_epochs),
                ("Validation games", self.dagger_validation_games),
                ("Training seed", self.dagger_seed),
                ("Validation seed start", self.dagger_validation_seed),
                ("High-stack label weight", self.dagger_high_weight),
                ("Line-clear label weight", self.dagger_line_weight),
                ("Output checkpoint", self.dagger_output),
            )
        ):
            self._field(tab, label, value, row)
        ttk.Label(
            tab,
            text=(
                "Starts from planner demonstrations, then rolls out the learner, "
                "labels learner-visited boards with the planner, and retrains. "
                "Selection uses closed-loop validation games; keep final benchmark "
                "seeds separate."
            ),
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _build_nes_tab(self):
        tab = self._make_tab("NES fine-tune")
        self.nes_rom = tk.StringVar()
        self.nes_rotation_table = tk.StringVar(
            value="configs\\rotation_table.json"
        )
        self.nes_name = tk.StringVar(value="nes_finetune")
        self.nes_steps = tk.StringVar(value="50000")
        self.nes_init = tk.StringVar()
        self.nes_render = tk.BooleanVar(value=False)
        ttk.Label(tab, text="ROM file").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Entry(tab, textvariable=self.nes_rom).grid(
            row=0, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.nes_rom, "NES ROM files", "*.nes"
            ),
        ).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(tab, text="Rotation table").grid(
            row=1, column=0, sticky="w", pady=5
        )
        ttk.Entry(tab, textvariable=self.nes_rotation_table).grid(
            row=1, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.nes_rotation_table, "JSON rotation tables", "*.json"
            ),
        ).grid(row=1, column=2, padx=(6, 0))
        self._field(tab, "Run name", self.nes_name, 2)
        self._field(tab, "Piece placements", self.nes_steps, 3)
        ttk.Label(tab, text="Initialize from checkpoint").grid(
            row=4, column=0, sticky="w", pady=5
        )
        ttk.Entry(tab, textvariable=self.nes_init).grid(
            row=4, column=1, sticky="ew", pady=5, padx=(8, 0)
        )
        ttk.Button(
            tab,
            text="Browse",
            command=lambda: self._browse_file(
                self.nes_init, "PyTorch checkpoints", "*.pt"
            ),
        ).grid(row=4, column=2, padx=(6, 0))
        ttk.Checkbutton(tab, text="Show emulator window", variable=self.nes_render).grid(
            row=5, column=1, sticky="w", pady=5
        )
        ttk.Label(
            tab,
            text="Requires a legally obtained ROM and a calibrated rotation table. GUI cancellation stops the child training process.",
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_candidate_tab(self):
        tab = self._make_tab("Candidate scorer")
        self.candidate_examples = tk.StringVar(value="5000")
        self.candidate_rollouts = tk.StringVar(value="2500")
        self.candidate_iterations = tk.StringVar(value="3")
        self.candidate_epochs = tk.StringVar(value="6")
        self.candidate_validation_games = tk.StringVar(value="10")
        self.candidate_seed = tk.StringVar(value="17")
        self.candidate_validation_seed = tk.StringVar(value="10000")
        self.candidate_output = tk.StringVar(
            value="artifacts\\checkpoints\\candidate_ranker_seed17_large.pt"
        )
        fields = (
            ("Initial expert states", self.candidate_examples),
            ("Learner rollout states / round", self.candidate_rollouts),
            ("Correction rounds", self.candidate_iterations),
            ("Epochs / round", self.candidate_epochs),
            ("Validation games", self.candidate_validation_games),
            ("Training seed", self.candidate_seed),
            ("Validation seed start", self.candidate_validation_seed),
            ("Output checkpoint", self.candidate_output),
        )
        for row, (label, value) in enumerate(fields):
            self._field(tab, label, value, row)
        ttk.Label(
            tab,
            text=(
                "Scores the legal afterstates with a shared model, then adds "
                "planner labels from learner-visited boards. Uses closed-loop "
                "validation; keep benchmark seeds separate."
            ),
            style="Hint.TLabel",
            wraplength=380,
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _browse_file(self, variable, label, pattern):
        chosen = filedialog.askopenfilename(
            initialdir=str(ROOT),
            filetypes=((label, pattern), ("All files", "*.*")),
        )
        if chosen:
            variable.set(os.path.relpath(chosen, ROOT))

    @staticmethod
    def _project_path(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    @staticmethod
    def _validate_run_name(value):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("Run name may contain only letters, numbers, _ and -")
        return value

    @staticmethod
    def _parse_positive_int(value, label):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer") from exc
        if parsed < 1:
            raise ValueError(f"{label} must be positive")
        return parsed

    @staticmethod
    def _parse_seeds(value, label):
        try:
            seeds = [int(seed) for seed in value.split()]
        except ValueError as exc:
            raise ValueError(f"{label} must be space-separated integers") from exc
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"{label} must contain unique integer seeds")
        return seeds

    def _selected_command(self):
        tab_index = self.tabs.index(self.tabs.select())
        if tab_index == 0:
            name = self._validate_run_name(self.dqn_name.get().strip())
            steps = self._parse_positive_int(self.dqn_steps.get(), "Training placements")
            seed = int(self.dqn_seed.get())
            validation_seeds = self._parse_seeds(
                self.dqn_seeds.get(), "Validation seeds"
            )
            if int(self.dqn_seed.get()) in validation_seeds:
                raise ValueError("Training seed must not overlap validation seeds")
            command = [
                "train_tetrisgym_dqn.py",
                "--agent-name",
                name,
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--validation-seeds",
                *map(str, validation_seeds),
                "--validation-max-steps",
                str(
                    self._parse_positive_int(
                        self.dqn_validation_cap.get(), "Validation max placements"
                    )
                ),
                "--reward-mode",
                self.dqn_reward.get(),
            ]
            if self.dqn_init.get().strip():
                command.extend(("--init-checkpoint", self.dqn_init.get().strip()))
            return command
        if tab_index == 1:
            command = [
                "train_tetrisgym_imitation.py",
                "--steps",
                str(self._parse_positive_int(self.imit_steps.get(), "Training examples")),
                "--validation-steps",
                str(self._parse_positive_int(self.imit_validation.get(), "Held-out examples")),
                "--epochs",
                str(self._parse_positive_int(self.imit_epochs.get(), "Epochs")),
                "--seed",
                str(int(self.imit_seed.get())),
                "--validation-seed",
                str(int(self.imit_validation_seed.get())),
                "--high-stack-weight",
                str(float(self.imit_high_weight.get())),
                "--line-clear-weight",
                str(float(self.imit_clear_weight.get())),
                "--out",
                self.imit_output.get().strip(),
            ]
            return command
        if tab_index == 2:
            training_seed = int(self.dagger_seed.get())
            validation_seed = int(self.dagger_validation_seed.get())
            validation_games = self._parse_positive_int(
                self.dagger_validation_games.get(), "Validation games"
            )
            validation_seeds = set(
                range(validation_seed, validation_seed + validation_games)
            )
            if training_seed in validation_seeds:
                raise ValueError("Training seed must not overlap validation seeds")
            return [
                "train_tetrisgym_dagger.py",
                "--initial-examples",
                str(
                    self._parse_positive_int(
                        self.dagger_examples.get(), "Initial expert examples"
                    )
                ),
                "--rollout-steps",
                str(
                    self._parse_positive_int(
                        self.dagger_rollouts.get(), "Learner rollout examples"
                    )
                ),
                "--iterations",
                str(
                    self._parse_positive_int(
                        self.dagger_iterations.get(), "Correction rounds"
                    )
                ),
                "--epochs",
                str(self._parse_positive_int(self.dagger_epochs.get(), "Epochs")),
                "--validation-games",
                str(validation_games),
                "--seed",
                str(training_seed),
                "--validation-seed",
                str(validation_seed),
                "--high-stack-weight",
                str(float(self.dagger_high_weight.get())),
                "--line-clear-weight",
                str(float(self.dagger_line_weight.get())),
                "--out",
                self.dagger_output.get().strip(),
            ]
        if tab_index == 3:
            training_seed = int(self.candidate_seed.get())
            validation_seed = int(self.candidate_validation_seed.get())
            validation_games = self._parse_positive_int(
                self.candidate_validation_games.get(), "Validation games"
            )
            training_seeds = set(
                range(
                    training_seed,
                    training_seed
                    + self._parse_positive_int(
                        self.candidate_iterations.get(), "Correction rounds"
                    )
                    + 1,
                )
            )
            validation_seeds = set(
                range(validation_seed, validation_seed + validation_games)
            )
            if training_seeds & validation_seeds:
                raise ValueError("Training and validation seeds must be disjoint")
            return [
                "train_tetrisgym_candidate.py",
                "--initial-examples",
                str(
                    self._parse_positive_int(
                        self.candidate_examples.get(), "Initial expert states"
                    )
                ),
                "--rollout-steps",
                str(
                    self._parse_positive_int(
                        self.candidate_rollouts.get(), "Learner rollout states"
                    )
                ),
                "--iterations",
                str(
                    self._parse_positive_int(
                        self.candidate_iterations.get(), "Correction rounds"
                    )
                ),
                "--epochs",
                str(
                    self._parse_positive_int(
                        self.candidate_epochs.get(), "Epochs"
                    )
                ),
                "--validation-games",
                str(validation_games),
                "--seed",
                str(training_seed),
                "--validation-seed",
                str(validation_seed),
                "--out",
                self.candidate_output.get().strip(),
            ]
        if tab_index == 4:
            rom = self._project_path(self.nes_rom.get().strip())
            rotation_table = self._project_path(
                self.nes_rotation_table.get().strip()
            )
            if not rom.is_file():
                raise ValueError("Select an existing legally obtained NES ROM")
            if not rotation_table.is_file():
                raise ValueError("Select an existing calibrated rotation table")
            name = self._validate_run_name(self.nes_name.get().strip())
            command = [
                "train_placement_dqn.py",
                "--rom",
                str(rom),
                "--rotation-table",
                str(rotation_table),
                "--agent-name",
                name,
                "--steps",
                str(self._parse_positive_int(self.nes_steps.get(), "Piece placements")),
            ]
            if self.nes_init.get().strip():
                command.extend(("--init-checkpoint", self.nes_init.get().strip()))
            if self.nes_render.get():
                command.append("--render")
            return command
        if tab_index == 6:
            policy = self.watch_policy.get()
            delay = float(self.watch_delay.get())
            if delay < 0:
                raise ValueError("Frame delay must be non-negative")
            if self.watch_environment.get() == "NES emulator":
                if policy == "dqn":
                    raise ValueError(
                        "NES watching supports the planner or candidate scorer, not the simulator DQN"
                    )
                rom = self._project_path(self.watch_rom.get().strip())
                rotation_table = self._project_path(
                    self.watch_rotation_table.get().strip()
                )
                if not rom.is_file():
                    raise ValueError(
                        "Select your legally obtained NES ROM in the Visual watch tab"
                    )
                if not rotation_table.is_file():
                    raise ValueError("Select an existing calibrated rotation table")
                command = [
                    "watch_candidate_nes.py",
                    "--policy",
                    policy,
                    "--rom",
                    str(rom),
                    "--rotation-table",
                    str(rotation_table),
                    "--pieces",
                    str(
                        self._parse_positive_int(
                            self.watch_pieces.get(), "NES placements"
                        )
                    ),
                    "--delay",
                    str(delay),
                ]
                if policy == "candidate":
                    checkpoint = self.watch_checkpoint.get().strip()
                    if not checkpoint or not self._project_path(checkpoint).is_file():
                        raise ValueError(
                            "Select an existing candidate scorer checkpoint"
                        )
                    command.extend(("--checkpoint", checkpoint))
                return command
            command = [
                "watch_tetrisgym.py",
                "--policy",
                policy,
                "--episodes",
                str(int(self.watch_episodes.get())),
                "--delay",
                str(delay),
                "--seed",
                str(int(self.watch_seed.get())),
            ]
            episodes = int(self.watch_episodes.get())
            if episodes < 0:
                raise ValueError("Episodes and delay must be non-negative")
            if policy != "planner":
                checkpoint = self.watch_checkpoint.get().strip()
                if not checkpoint or not self._project_path(checkpoint).is_file():
                    raise ValueError("Select an existing checkpoint for the learned policy")
                command.extend(("--checkpoint", checkpoint))
            return command
        seeds = self._parse_seeds(self.eval_seeds.get(), "Evaluation seeds")
        steps = self._parse_positive_int(self.eval_steps.get(), "Max placements")
        command = [
            "evaluate_tetrisgym.py",
            "--seeds",
            *map(str, seeds),
            "--max-steps",
            str(steps),
            "--output",
            self.eval_output.get().strip(),
            "--reward-mode",
            self.eval_reward.get(),
        ]
        checkpoint = self.eval_checkpoint.get().strip()
        if checkpoint:
            name = self.eval_name.get().strip()
            if not name:
                raise ValueError("Policy label is required when a checkpoint is selected")
            flag = (
                "--candidate-checkpoint"
                if self.eval_checkpoint_type.get() == "Candidate scorer"
                else "--checkpoint"
            )
            command.extend((flag, f"{name}={checkpoint}"))
        return command

    def _start_selected(self):
        if self.process is not None and self.process.poll() is None:
            messagebox.showwarning("Run already active", "Stop the current run first.")
            return
        try:
            arguments = self._selected_command()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid run settings", str(exc))
            return
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        script = ROOT / "src" / arguments[0]
        command = [str(python), "-u", str(script), *arguments[1:]]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._append_log(f"\n> {subprocess.list2cmdline(command)}\n")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            messagebox.showerror("Could not start run", str(exc))
            return
        self.status.set("Running")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        threading.Thread(target=self._read_process, args=(self.process,), daemon=True).start()

    def _read_process(self, process):
        if process.stdout is not None:
            for line in process.stdout:
                self.output_queue.put(("line", line))
        return_code = process.wait()
        self.output_queue.put(("exit", return_code))

    def _stop_process(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.status.set("Stopping...")

    def _drain_output(self):
        try:
            while True:
                kind, payload = self.output_queue.get_nowait()
                if kind == "line":
                    self._append_log(payload)
                else:
                    self.status.set(
                        "Finished" if payload == 0 else f"Exited with code {payload}"
                    )
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._drain_output)

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")


def main():
    root = tk.Tk()
    TetrisLabApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
