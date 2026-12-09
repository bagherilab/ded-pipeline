"""Desktop GUI (PySide6) that sets up an ARCADE calibration run directory.

Launch with ``python -m inverse_design.gui [template.xml | run_spec.json]``. The
GUI does not run the calibration: it exports a run directory that is run with
``python -m inverse_design.gui.run <run_dir>/run_spec.json``.
"""

from __future__ import annotations

import math
import os
import platform
import re
import sys
from datetime import date
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Sequence

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inverse_design.gui import constraints, export, metrics_plugin, xml_template
from inverse_design.gui._widgets import (
    CenteredCheckDelegate,
    CollapsibleSection,
    NoFocusDelegate,
)
from inverse_design.gui.spec import (
    ClusterSettings,
    DEFAULT_JAVA_XMX,
    EXAMPLE_JAVA_XMX,
    SPEC_FILENAME,
    DetectedParam,
    Hyperparameters,
    MetricSpec,
    ParameterSpec,
    ParamRef,
    RunPaths,
    RunSpec,
    SimulationSettings,
)

TICKS_PER_DAY = 1440  # 1 ARCADE tick = 1 minute
# Hyak's Java module: newer ARCADE JARs need Java 21+, and Hyak has no JDK 21 module.
HYAK_JAVA_MODULE = "openjdk/23.0.1"
XML_FILTER = "ARCADE XML template (*.xml);;All files (*)"


def _repo_root() -> Path:
    """The repository holding this package (first parent with pyproject.toml), else cwd.

    File dialogs start here, so the sample templates and the JAR are a few clicks away.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


JAR_FILTER = "ARCADE JAR (*.jar);;All files (*)"
PY_FILTER = "Python file (*.py);;All files (*)"
SPEC_FILTER = f"Run spec ({SPEC_FILENAME} *.json);;All files (*)"
STAGE_NAMES = (
    "Screen 1 — ARCADE template & parameters",
    "Screen 2 — Target metrics",
    "Screen 3 — DED settings & export",
)
PRIMARY_STYLE = "font-weight: bold; background: #d8e8d2;"
SMALL_BUTTON_STYLE = "min-height: 0px; padding: 2px 10px;"
INVALID_BG = QColor("#f6d3d3")
# White cells can be typed in or clicked; every other cell is grey.
READONLY_BG = QColor("#ececec")  # information only (name, template value, description)
LOCKED_BG = QColor("#e4e4e4")  # a cell that cannot be edited until its row is ticked
LOCKED_FG = QColor("#8a8a8a")
INDEX_ROLE = Qt.ItemDataRole.UserRole  # parameter table: the row's index in detected


class SortItem(QTableWidgetItem):
    """Sorts numbers by value, tick boxes ticked first, and other text by name."""

    def _key(self) -> tuple:
        if not self.text() and self.data(Qt.ItemDataRole.CheckStateRole) is not None:
            return (0, self.checkState() != Qt.CheckState.Checked)
        value = _parse_float(self.text())
        return (1, value) if value is not None else (2, self.text().lower())

    def __lt__(self, other: QTableWidgetItem) -> bool:
        mine = self._key()
        theirs = other._key() if isinstance(other, SortItem) else (2, other.text().lower())
        if mine[0] != theirs[0]:
            return mine[0] < theirs[0]
        return mine[1] < theirs[1]


def _readonly_item(text: str) -> QTableWidgetItem:
    item = SortItem(text)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
    item.setData(Qt.ItemDataRole.BackgroundRole, READONLY_BG)
    return item


def _toggle_check(item: QTableWidgetItem) -> None:
    checked = item.checkState() == Qt.CheckState.Checked
    item.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)


def _on_wsl() -> bool:
    """Running under Windows Subsystem for Linux (WSLg draws the windows)."""
    return "WSL_DISTRO_NAME" in os.environ or "microsoft" in platform.uname().release.lower()


def _use_path_bar(dialog: QFileDialog) -> None:
    """Replace the dialog's 'Look in' list with a path field.

    Under WSLg the list's popup stays drawn after a pick until the next click (closing
    and redrawing it does not help), so on WSL the dialog has no popup: type or paste a
    folder and press Enter, or use the shortcuts on the left and the arrow buttons.
    """
    combo = dialog.findChild(QComboBox, "lookInCombo")
    if combo is None:  # a native dialog
        return
    bar = QLineEdit(dialog.directory().absolutePath())
    bar.setObjectName("lookInPath")
    bar.setToolTip("Type or paste a folder and press Enter")

    def go() -> None:
        path = Path(bar.text().strip()).expanduser()
        if path.is_dir():
            dialog.setDirectory(str(path))
        else:
            bar.setText(dialog.directory().absolutePath())

    bar.returnPressed.connect(go)
    dialog.directoryEntered.connect(bar.setText)
    parent_layout = combo.parentWidget().layout()
    if parent_layout is None or parent_layout.replaceWidget(combo, bar) is None:
        bar.deleteLater()
        return
    combo.hide()


def _check_item(checked: bool) -> QTableWidgetItem:
    """A tick box cell toggled by a click anywhere in it (see ``_toggle_check``)."""
    item = SortItem()
    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    return item


def _set_unlocked(item: QTableWidgetItem, unlocked: bool) -> None:
    """Editable (white) when its row is ticked, else locked (grey)."""
    flags = Qt.ItemFlag.ItemIsEnabled
    if unlocked:
        flags |= Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable
    item.setFlags(flags)
    if item.data(Qt.ItemDataRole.BackgroundRole) != INVALID_BG:
        item.setData(Qt.ItemDataRole.BackgroundRole, None if unlocked else LOCKED_BG)
    item.setData(Qt.ItemDataRole.ForegroundRole, None if unlocked else LOCKED_FG)


CUSTOM_HELP = (
    "A custom metrics file is a plain Python file with one function per metric. Each "
    "function receives ONE seed of one particle and returns a float; the pipeline takes "
    "the median (column <name>) and the SD (column <name>_std) across seeds. To reuse "
    "your own analysis code, pass it the raw files: seed.cells_file(t), "
    "seed.locations_file(t), seed.last_timestamp. Add the modules it imports under "
    "Analysis code: they are copied into the run directory. 'New file with examples…' "
    "writes a commented example file."
)
CUSTOM_HELP_SHORT = "Your own metrics: a .py file with one function per metric (hover for details)."
SLURM_RUN_NOTE = (
    "Copy the run directory to the cluster, then: source env.sh && bash run.sh --dry-run; "
    "sbatch slurm_run.sh. Re-submitting resumes; README.txt in the folder lists every step."
)
LOCAL_RUN_NOTE = (
    "Runs every generation on this computer until final_summary.png exists; re-running resumes."
)
SLURM_NOTE = (
    "Written into env.sh and the Slurm scripts. sbatch slurm_run.sh runs every generation "
    "over several nodes of 'CPUs per node' CPUs each. env.sh must load Java and the Python "
    "environment of inverse_design."
)
TOTAL_CPUS_NOTE = (
    "How many CPUs one generation uses at once, in node jobs of 'CPUs per node' CPUs "
    "(left). More CPUs finish a generation sooner but wait longer in the queue; on Hyak, "
    "hyakalloc shows your account's free CPUs."
)
JAVA_XMX_NOTE = (
    "Largest heap of each ARCADE simulation, passed to java as -Xmx (here and on Slurm). "
    "Blank leaves the JVM default, a quarter of the memory java sees; on a Slurm node that "
    "is often the whole job's memory, for every simulation at once, so large simulations "
    "(e.g. with vasculature) can exhaust it together. Set a heap below Memory per CPU, "
    f"e.g. {EXAMPLE_JAVA_XMX} with 4G."
)
ENV_PLACEHOLDER = (
    f"e.g. (Hyak)\nmodule load {HYAK_JAVA_MODULE}\ncommand -v conda >/dev/null || module load conda\n"
    "conda activate /gscratch/<group>/<user>/ded_env"
)
ENV_NOTE = (
    "Prefilled for UW Hyak from Account and Cluster folder: the environment created once "
    "with the README's cluster setup (step 5). Account cheme uses the lab's shared "
    "environment, so its members skip step 5. Edit it if your path or cluster differs."
)

# Slurm accounts whose members share one installed environment on Hyak, so they skip the
# README's install step (step 5). Every other account installs its own (see the README).
SHARED_ENVS = {"cheme": "/gscratch/cheme/chiu/ded_env"}


def default_env_setup(account: str, user: str) -> str:
    """env.sh lines for the README's Hyak setup: Java and the Python environment.

    The environment is the account's shared one (``SHARED_ENVS``) or else
    /gscratch/<group>/<user>/ded_env, where ``<group>`` is the Slurm account and
    ``<user>`` the user's folder under it; an empty value stays a placeholder that the
    validation flags.
    """
    group = account.strip() or "<group>"
    folder = user.strip() or "<user>"
    env = SHARED_ENVS.get(group, f"/gscratch/{group}/{folder}/ded_env")
    # `module load conda` fails when conda is already active (Lmod refuses it, and sbatch
    # passes the submitting shell's environment on), so load it only when conda is missing.
    return (
        f"module load {HYAK_JAVA_MODULE}\n"
        "command -v conda >/dev/null || module load conda\n"
        f"conda activate {env}"
    )


def env_setup_warnings(env_setup: str) -> list[str]:
    """Why an exported env.sh would not find Python (warnings, not export blockers)."""
    text = env_setup.strip()
    if not text:
        return [
            "Environment setup is empty: env.sh will not load Java or Python, so run.sh "
            "fails on the cluster until you edit env.sh there."
        ]
    if re.search(r"<[A-Za-z_]+>", text):
        return [
            "Environment setup still has a placeholder such as <group> or <user>: replace it "
            "with your path, or env.sh fails."
        ]
    return []


DED_NOTE = (
    "These settings control the DED search, not a single simulation: each generation "
    "tries 'Particles per generation' parameter sets, and every particle runs the ARCADE "
    "settings of Screen 1 (all its seeds)."
)
DED_DEFAULTS_NOTE = (
    "The defaults are the paper's ARCADE calibration (1024 particles, 5 generations); "
    "fewer particles finish sooner but fit less closely."
)
CPU_NOTE = (
    "On a cluster, the CPUs one node job uses (32 on Hyak's 40-core nodes); on this "
    "computer, how many simulations run at a time."
)
REQUIRED_NOTE = "Fields marked * are required."


def _fmt(value: float) -> str:
    """Compact number display that round-trips through float()."""
    return f"{value:.6g}"


def _parse_float(text: str) -> Optional[float]:
    try:
        value = float(text.strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fallback_range(value: float) -> tuple[float, float]:
    """[0.5x, 1.5x] (ordered), or [0, 1] for zero; used if default_range fails."""
    if value == 0:
        return 0.0, 1.0
    low, high = sorted((0.5 * value, 1.5 * value))
    return low, high


def _owner_text(ref: ParamRef) -> str:
    owner = " ".join(part for part in (ref.owner_tag, ref.owner_id) if part) or "(top level)"
    if ref.operation:
        owner += f" ({ref.operation})"
    return owner


def template_summary(path: Path) -> dict[str, list[str]]:
    """Ids of populations, layers, components and actions declared in a template."""
    summary: dict[str, list[str]] = {}
    root = ET.parse(path).getroot()
    for tag in ("population", "layer", "component", "action"):
        ids = [el.get("id", "") for el in root.iter(tag) if el.get("id")]
        if ids:
            summary[tag] = ids
    return summary


class DaysSpinBox(QDoubleSpinBox):
    """Days with four decimals but trailing zeros hidden (7 instead of 7.0000)."""

    def __init__(self, minimum: float, maximum: float) -> None:
        super().__init__()
        self.setDecimals(4)
        self.setRange(minimum, maximum)
        self.setSingleStep(0.5)
        self.setSuffix(" days")

    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt override
        return f"{value:.4f}".rstrip("0").rstrip(".")


class MetricTable(QTableWidget):
    """One row per metric; tick the median and/or SD (``_std``) statistic and set targets.

    A target cell is editable only while its statistic is ticked; a click anywhere in a
    tick cell toggles it.
    """

    COLUMNS = (
        "Metric",
        "Unit",
        "Fit",
        "Median target",
        "Fit",
        "SD target (_std)",
        "Description",
    )
    COLUMN_TIPS = {
        2: "Tick to fit the median across seeds, then enter its target",
        4: "Tick to fit the SD across seeds (column <name>_std), then enter its target",
    }
    STATS = ((2, 3, ""), (4, 5, "_std"))

    def __init__(self) -> None:
        super().__init__(0, len(self.COLUMNS))
        self.setHorizontalHeaderLabels(self.COLUMNS)
        for col, tip in self.COLUMN_TIPS.items():
            self.horizontalHeaderItem(col).setToolTip(tip)
        self.verticalHeader().setVisible(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setItemDelegate(NoFocusDelegate(self))
        self._check_delegate = CenteredCheckDelegate(self)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for check_col, target_col, _ in self.STATS:
            self.setItemDelegateForColumn(check_col, self._check_delegate)
            header.setSectionResizeMode(check_col, QHeaderView.ResizeMode.Fixed)
            self.setColumnWidth(check_col, 34)
            header.setSectionResizeMode(target_col, QHeaderView.ResizeMode.Fixed)
            self.setColumnWidth(target_col, 110)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.names: list[str] = []
        self.cellClicked.connect(self._on_cell_clicked)

    def _on_cell_clicked(self, row: int, col: int) -> None:
        for check_col, _, _ in self.STATS:
            if col == check_col:
                _toggle_check(self.item(row, col))
                self._lock_targets(row)

    def _lock_targets(self, row: int) -> None:
        self.blockSignals(True)
        for check_col, target_col, _ in self.STATS:
            checked = self.item(row, check_col).checkState() == Qt.CheckState.Checked
            _set_unlocked(self.item(row, target_col), checked)
        self.blockSignals(False)

    def set_metrics(self, rows: Sequence[tuple[str, str, str]]) -> None:
        """Replace rows with ``(name, unit, description)``; keep ticks/targets by name."""
        previous = self.state()
        self.blockSignals(True)
        self.setRowCount(0)
        self.names = [name for name, _, _ in rows]
        for row, (name, unit, description) in enumerate(rows):
            self.insertRow(row)
            self._set(row, 0, name, editable=False)
            self._set(row, 1, unit, editable=False)
            for check_col, target_col, suffix in self.STATS:
                checked, target = previous.get(name + suffix, (False, ""))
                self.setItem(row, check_col, _check_item(checked))
                self._set(row, target_col, target, editable=True)
            self._set(row, 6, description, editable=False)
            self.item(row, 6).setToolTip(description)
        self.blockSignals(False)
        for row in range(self.rowCount()):
            self._lock_targets(row)

    def _set(self, row: int, col: int, text: str, editable: bool) -> None:
        if editable:
            item = QTableWidgetItem(text)
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsEditable
                | Qt.ItemFlag.ItemIsSelectable
            )
        else:
            item = _readonly_item(text)
        self.setItem(row, col, item)

    def state(self) -> dict[str, tuple[bool, str]]:
        """``{column name: (checked, target text)}`` for every statistic."""
        out: dict[str, tuple[bool, str]] = {}
        for row, name in enumerate(self.names):
            for check_col, target_col, suffix in self.STATS:
                checked = self.item(row, check_col).checkState() == Qt.CheckState.Checked
                out[name + suffix] = (checked, self.item(row, target_col).text())
        return out

    def selected(self, source: str) -> tuple[list[MetricSpec], list[str]]:
        """Ticked statistics as MetricSpecs plus problems (missing/invalid targets)."""
        specs: list[MetricSpec] = []
        problems: list[str] = []
        for name, (checked, text) in self.state().items():
            if not checked:
                continue
            target = _parse_float(text)
            if target is None:
                problems.append(f"Metric {name}: enter a numeric target value.")
            else:
                spec = MetricSpec(name=name, source=source, target=target)  # type: ignore[arg-type]
                specs.append(spec)
        return specs, problems

    def apply(self, metrics: Sequence[MetricSpec]) -> list[str]:
        """Tick the given metrics and set targets; return names not in the table."""
        self.blockSignals(True)
        for row in range(self.rowCount()):
            for check_col, _, _ in self.STATS:
                self.item(row, check_col).setCheckState(Qt.CheckState.Unchecked)
        missing: list[str] = []
        for metric in metrics:
            base, col = metric.name, self.STATS[0]
            if base not in self.names and base.endswith("_std"):
                base, col = base[: -len("_std")], self.STATS[1]
            if base not in self.names:
                missing.append(metric.name)
                continue
            row = self.names.index(base)
            self.item(row, col[0]).setCheckState(Qt.CheckState.Checked)
            self.item(row, col[1]).setText(_fmt(metric.target))
        self.blockSignals(False)
        for row in range(self.rowCount()):
            self._lock_targets(row)
        return missing

    def checked_count(self) -> int:
        return sum(1 for checked, _ in self.state().values() if checked)


class CustomMetricTestWorker(QThread):
    """Runs ``metrics_plugin.test_custom_metrics`` off the UI thread."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self, sim_folder: Path, custom_file: Path, code_paths: Sequence[Path] = ()
    ) -> None:
        super().__init__()
        self.sim_folder = sim_folder
        self.custom_file = custom_file
        self.code_paths = list(code_paths)

    def run(self) -> None:
        try:
            results = metrics_plugin.test_custom_metrics(
                self.sim_folder, self.custom_file, self.code_paths
            )
            self.succeeded.emit(results)
        except Exception:
            self.failed.emit(traceback.format_exc())


class TextReportDialog(QDialog):
    """Read-only monospace text, e.g. the dry-run report."""

    def __init__(self, parent: QWidget, title: str, text: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        view = QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setStyleSheet("QPlainTextEdit { font-family: Menlo, Consolas, monospace; }")
        layout.addWidget(view, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class MetricTestDialog(QDialog):
    """Per-seed values and errors of each custom metric on one sample particle."""

    def __init__(self, parent: QWidget, sim_folder: Path, results: list) -> None:
        super().__init__(parent)
        self.setWindowTitle("Custom metric test")
        self.resize(900, 520)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Sample output: {sim_folder}"))
        n_seeds = max((len(r.per_seed) for r in results), default=0)
        table = QTableWidget(len(results), 4 + n_seeds)
        table.setHorizontalHeaderLabels(
            ["Metric", "Median", "SD", "Failed seeds"] + [f"seed {i}" for i in range(n_seeds)]
        )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        errors: list[str] = []
        for row, res in enumerate(results):
            n_failed = sum(1 for v in res.per_seed if not math.isfinite(v))
            cells = [res.name, _fmt(res.median), _fmt(res.std), str(n_failed)]
            cells += [_fmt(v) for v in res.per_seed]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 3 and n_failed:
                    item.setBackground(INVALID_BG)
                table.setItem(row, col, item)
            errors += [f"[{res.name}] {err}" for err in res.errors]
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(table, 2)
        layout.addWidget(QLabel(f"Errors ({len(errors)})"))
        error_box = QPlainTextEdit("\n\n".join(errors) if errors else "No errors.")
        error_box.setReadOnly(True)
        layout.addWidget(error_box, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class ArcadeSetupWindow(QMainWindow):
    """Three screens: template & parameters, target metrics, run settings & export."""

    DEFAULT_WINDOW_SIZE = (980, 760)
    PARAM_COLUMNS = ("Perturb", "Parameter", "Template value", "Min", "Max")
    MIN_COL, MAX_COL = 3, 4

    def __init__(self) -> None:
        super().__init__()
        self.template_path: Optional[Path] = None
        self.detected: list[DetectedParam] = []
        self.seed_start = 0
        self.custom_file: Optional[Path] = None
        self.custom_error: Optional[str] = None
        self.analysis_code: list[Path] = []
        self.recent_dirs: list[Path] = []  # folders picked in file dialogs, latest first
        self.hidden_hyper = Hyperparameters()  # keeps fields the form does not show
        self.test_worker: Optional[CustomMetricTestWorker] = None
        self.last_export: Optional[Path] = None
        self.last_dry_run: Optional[tuple[bool, str]] = None
        self._configure_window()
        self._build_ui()
        self._load_builtin_metrics()
        self._update_sim_labels()
        self.refresh_validation()

    # ------------------------------------------------------------------ window
    def _configure_window(self) -> None:
        self.setWindowTitle("ARCADE calibration setup")
        target_w, target_h = self.DEFAULT_WINDOW_SIZE
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = max(860, min(target_w, avail.width() - 40))
            target_h = max(640, min(target_h, avail.height() - 80))
        self.resize(target_w, target_h)
        self.setStyleSheet("""
            QMainWindow { background: #e6e6e6; }
            QMenuBar { background: #f7f7f7; border-top: 1px solid #9a9a9a;
                       border-bottom: 1px solid #b5b5b5; }
            QGroupBox { background: #f4f4f4; border: 1px solid #858585; margin-top: 10px;
                        font-weight: bold; padding: 4px 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QGroupBox QLabel, QGroupBox QCheckBox { font-weight: normal; }
            QGroupBox QTableWidget, QGroupBox QListWidget, QGroupBox QPlainTextEdit,
            QGroupBox QSpinBox, QGroupBox QDoubleSpinBox, QGroupBox QComboBox,
            QGroupBox QHeaderView { font-weight: normal; }
            QLineEdit { background: white; border: 1px solid #9a9a9a; }
            QPushButton { background: #ececec; border: 1px solid #777; padding: 4px 10px;
                          min-height: 24px; font-weight: normal; }
            QPushButton:hover { background: #ffffff; }
            QPushButton:pressed { background: #c9c9c9; }
            QPushButton:disabled { color: #888; background: #dedede; border-color: #b3b3b3; }
            """)
        self.setStatusBar(QStatusBar())
        menu = self.menuBar().addMenu("&File")
        for text, handler, shortcut in (
            ("Open ARCADE template…", self.choose_template, "Ctrl+O"),
            ("Open existing run_spec.json…", self.choose_run_spec, "Ctrl+Shift+O"),
            ("Export run directory", self.export_run_dir, "Ctrl+E"),
            ("Quit", self.close, "Ctrl+Q"),
        ):
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(handler)
            menu.addAction(action)

    def _build_ui(self) -> None:
        self.stage_pages = QStackedWidget()
        self.stage_pages.addWidget(self._page(self._build_screen1(), 0))
        self.stage_pages.addWidget(self._page(self._build_screen2(), 1))
        self.stage_pages.addWidget(self._page(self._build_screen3(), 2))
        self.stage_pages.currentChanged.connect(self._on_page_changed)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.stage_indicator = QLabel()
        self.stage_indicator.setStyleSheet(
            "padding: 6px 12px; background: #dfe6df; border-bottom: 1px solid #b0b0b0;"
            " font-size: 13px;"
        )
        layout.addWidget(self.stage_indicator)
        layout.addWidget(self.stage_pages)
        self.setCentralWidget(central)
        self._update_stage_indicator(0)
        self.statusBar().showMessage("Choose an ARCADE XML template to begin.")

    def _page(self, content: QWidget, index: int) -> QWidget:
        """Scrollable content plus a pinned bottom bar with Back/Continue."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(0)
        page_layout.addWidget(scroll)
        bar = QWidget()
        bar.setObjectName("nextBar")
        bar.setStyleSheet("#nextBar { border-top: 1px solid #b0b0b0; }")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 6, 10, 8)
        if index > 0:
            back = QPushButton(f"← Back to Screen {index}")
            back.clicked.connect(lambda: self.go_to(index - 1))
            row.addWidget(back)
        row.addStretch(1)
        if index < len(STAGE_NAMES) - 1:
            forward = QPushButton(f"Continue to Screen {index + 2} →")
            forward.clicked.connect(lambda: self.go_to(index + 1))
            row.addWidget(forward)
        page_layout.addWidget(bar)
        return page

    @staticmethod
    def _content(title: str, subtitle: str) -> tuple[QWidget, QVBoxLayout]:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        heading = QLabel(title)
        heading.setStyleSheet("font-size: 19px; font-weight: bold; color: #202020;")
        layout.addWidget(heading)
        sub = QLabel(subtitle)
        sub.setWordWrap(True)
        layout.addWidget(sub)
        return root, layout

    def go_to(self, index: int) -> None:
        self.stage_pages.setCurrentIndex(index)

    def _on_page_changed(self, index: int) -> None:
        self._update_stage_indicator(index)
        if index == 2:
            self.refresh_validation()

    def _update_stage_indicator(self, active: int) -> None:
        parts = []
        for index, name in enumerate(STAGE_NAMES):
            if index == active:
                parts.append(f"<span style='color:#202020; font-weight:700'>{name}</span>")
            else:
                parts.append(f"<span style='color:#9a9a9a'>{name}</span>")
        self.stage_indicator.setText("  →  ".join(parts))

    def _path_row(self, layout: QGridLayout, row: int, label: str, handler) -> QLineEdit:
        layout.addWidget(QLabel(label), row, 0)
        edit = QLineEdit()
        layout.addWidget(edit, row, 1)
        button = QPushButton("Browse…")
        button.setStyleSheet(SMALL_BUTTON_STYLE)
        button.clicked.connect(handler)
        layout.addWidget(button, row, 2)
        return edit

    # ---------------------------------------------------------------- screen 1
    def _build_screen1(self) -> QWidget:
        root, layout = self._content(
            STAGE_NAMES[0],
            "Pick the ARCADE template and JAR, then tick the parameters to perturb and set "
            f"their Min/Max. {REQUIRED_NOTE}",
        )
        layout.addWidget(self._build_input_box())
        layout.addWidget(self._build_summary_box())
        layout.addWidget(self._build_sim_box())
        layout.addWidget(self._build_param_box(), 1)
        return root

    @staticmethod
    def _param_box_title(count: int) -> str:
        return f"Detected parameters ({count}): tick at least one to perturb *"

    def _build_input_box(self) -> QGroupBox:
        box = QGroupBox("Input")
        grid = QGridLayout(box)
        grid.setColumnStretch(1, 1)
        self.template_edit = self._path_row(grid, 0, "ARCADE XML template *", self.choose_template)
        self.template_edit.setReadOnly(True)
        self.jar_edit = self._path_row(grid, 1, "ARCADE JAR *", self.choose_jar)
        self.jar_edit.setPlaceholderText("path to the ARCADE JAR on this computer")
        self.jar_edit.textChanged.connect(self.refresh_validation)
        return box

    def _build_summary_box(self) -> CollapsibleSection:
        self.summary_section = CollapsibleSection("Template contents", tag="read-only")
        self.summary_section.set_summary("no template loaded")
        column = QVBoxLayout(self.summary_section.body)
        column.setContentsMargins(8, 0, 8, 4)
        self.summary_label = QLabel("No template loaded.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column.addWidget(self.summary_label)
        return self.summary_section

    def _build_sim_box(self) -> CollapsibleSection:
        self.sim_section = CollapsibleSection("ARCADE simulation settings")
        self.sim_section.setToolTip("Read from the template; change them here if needed.")
        grid = QGridLayout(self.sim_section.body)
        grid.setContentsMargins(8, 0, 8, 4)
        self.seeds_spin = QSpinBox()
        self.seeds_spin.setRange(1, 10000)
        self.seeds_spin.setValue(10)
        self.duration_spin = DaysSpinBox(0.0007, 100000)
        self.duration_spin.setValue(7)
        self.interval_spin = DaysSpinBox(0.0007, 100000)
        self.interval_spin.setValue(0.5)
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(1, 100000)
        self.radius_spin.setValue(10)
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 100000)
        self.margin_spin.setValue(2)
        self.duration_ticks = QLabel()
        self.interval_ticks = QLabel()
        rows = (
            ("Seeds per particle", self.seeds_spin, None),
            ("Duration", self.duration_spin, self.duration_ticks),
            ("Snapshot interval", self.interval_spin, self.interval_ticks),
            ("Domain radius", self.radius_spin, None),
            ("Domain margin", self.margin_spin, None),
        )
        for row, (label, widget, extra) in enumerate(rows):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(widget, row, 1)
            if extra is not None:
                grid.addWidget(extra, row, 2)
            widget.valueChanged.connect(self._update_sim_labels)
        grid.setColumnStretch(3, 1)
        self.sim_status = QLabel()
        self.sim_status.setWordWrap(True)
        grid.addWidget(self.sim_status, len(rows), 0, 1, 4)
        return self.sim_section

    def _build_param_box(self) -> QGroupBox:
        self.param_box = QGroupBox(self._param_box_title(0))
        column = QVBoxLayout(self.param_box)
        tools = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter parameters…")
        self.filter_edit.textChanged.connect(self._apply_filter)
        tools.addWidget(QLabel("Filter:"))
        tools.addWidget(self.filter_edit, 1)
        perturb_all = QPushButton("Perturb all shown")
        perturb_all.setStyleSheet(SMALL_BUTTON_STYLE)
        perturb_all.clicked.connect(lambda: self._set_visible_checks(True))
        clear = QPushButton("Clear shown")
        clear.setStyleSheet(SMALL_BUTTON_STYLE)
        clear.clicked.connect(lambda: self._set_visible_checks(False))
        tools.addWidget(perturb_all)
        tools.addWidget(clear)
        self.param_count_label = QLabel("0 perturbed")
        tools.addWidget(self.param_count_label)
        column.addLayout(tools)

        self.param_table = QTableWidget(0, len(self.PARAM_COLUMNS))
        self.param_table.setHorizontalHeaderLabels(self.PARAM_COLUMNS)
        self.param_table.verticalHeader().setVisible(False)
        self.param_table.verticalHeader().setDefaultSectionSize(24)  # one line per row
        self.param_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.param_table.setItemDelegate(NoFocusDelegate(self.param_table))
        self.param_table.setItemDelegateForColumn(0, CenteredCheckDelegate(self.param_table))
        self.param_table.setMinimumHeight(240)
        header = self.param_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, self.MIN_COL, self.MAX_COL):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.param_table.setColumnWidth(col, 110)
        # A click on a column title sorts by it (again: reverse). Not setSortingEnabled:
        # that would re-sort, and move the row, while Min or Max is being edited.
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(1, Qt.SortOrder.AscendingOrder)
        header.sectionClicked.connect(self._sort_params)
        self.param_table.itemChanged.connect(self._on_param_item_changed)
        self.param_table.cellClicked.connect(self._on_param_cell_clicked)
        column.addWidget(self.param_table, 1)
        note = QLabel(
            "White cells can be edited. Tick a row to perturb it and unlock its Min/Max, a "
            "uniform prior (by default 0.5x–1.5x the template value). Click a column title "
            "to sort; hover a row to see where it is in the XML."
        )
        note.setWordWrap(True)
        column.addWidget(note)
        return self.param_box

    def _update_sim_labels(self) -> None:
        sim = self.simulation_settings()
        self.duration_ticks.setText(f"= {sim.ticks} ticks")
        self.interval_ticks.setText(f"= {sim.interval} ticks")
        problems = self._sim_problems(sim)
        warnings = constraints.simulation_warnings(sim)
        self.sim_section.set_summary(
            f"{sim.seeds} seeds · {sim.ticks / TICKS_PER_DAY:g} days · snapshots every "
            f"{sim.interval / TICKS_PER_DAY:g} days · radius {sim.radius}, margin {sim.margin}"
        )
        self.sim_section.set_problem(bool(problems))
        if problems:
            self.sim_status.setStyleSheet("color: #b00020;")
            self.sim_status.setText(" ".join(problems))
        elif warnings:
            self.sim_status.setStyleSheet("color: #8a5a00;")
            self.sim_status.setText(" ".join(warnings))
        else:
            snaps = sim.ticks // sim.interval
            self.sim_status.setStyleSheet("color: #2d6a2d;")
            self.sim_status.setText(
                f"{snaps} snapshot intervals per seed; seeds {sim.seed_start}–"
                f"{sim.seed_start + sim.seeds - 1}. 1 tick = 1 minute. "
                f"1 particle = 1 parameter set = {sim.seeds} ARCADE runs."
            )

    @staticmethod
    def _sim_problems(sim: SimulationSettings) -> list[str]:
        problems = []
        if sim.interval <= 0 or sim.ticks <= 0 or sim.ticks % sim.interval:
            problems.append("The snapshot interval must divide the duration.")
        elif sim.ticks // sim.interval < 2:
            problems.append("The duration must cover at least two snapshot intervals.")
        return problems

    def simulation_settings(self) -> SimulationSettings:
        return SimulationSettings(
            seeds=self.seeds_spin.value(),
            ticks=round(self.duration_spin.value() * TICKS_PER_DAY),
            interval=round(self.interval_spin.value() * TICKS_PER_DAY),
            radius=self.radius_spin.value(),
            margin=self.margin_spin.value(),
            seed_start=self.seed_start,
        )

    def set_simulation_settings(self, sim: SimulationSettings) -> None:
        self.seed_start = sim.seed_start
        self.seeds_spin.setValue(sim.seeds)
        self.duration_spin.setValue(sim.ticks / TICKS_PER_DAY)
        self.interval_spin.setValue(sim.interval / TICKS_PER_DAY)
        self.radius_spin.setValue(sim.radius)
        self.margin_spin.setValue(sim.margin)
        self._update_sim_labels()

    # ------------------------------------------------------------ file dialogs
    def _dialog_dir(self) -> str:
        """Start folder for every file dialog: the repository root."""
        return str(_repo_root())

    def _sidebar_dirs(self) -> list[Path]:
        """Shortcuts beside every file dialog: the repository, home, then recent folders."""
        out: list[Path] = []
        for path in [_repo_root(), Path.home(), *self.recent_dirs]:
            if path.is_dir() and path not in out:
                out.append(path)
        return out[:8]

    def _file_dialog(
        self,
        caption: str,
        name_filter: str = "",
        mode: QFileDialog.FileMode = QFileDialog.FileMode.ExistingFile,
        save_name: Optional[str] = None,
    ) -> list[str]:
        """Run a file dialog at the repository root, with the folder shortcuts beside it.

        One click on a shortcut changes folder. On WSL a path field replaces the 'Look
        in' list, whose popup stays on screen there (``_use_path_bar``).
        """
        dialog = QFileDialog(self, caption, self._dialog_dir(), name_filter)
        dialog.setFileMode(mode)
        if mode == QFileDialog.FileMode.Directory:
            dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        if save_name is not None:
            dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
            dialog.selectFile(save_name)
        dialog.setSidebarUrls([QUrl.fromLocalFile(str(p)) for p in self._sidebar_dirs()])
        if _on_wsl():
            dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)  # builds its widgets
            _use_path_bar(dialog)
        splitter = dialog.findChild(QSplitter, "splitter")
        if splitter is not None:  # Qt's own dialog: room for the shortcut names and dates
            dialog.resize(max(dialog.width(), 780), max(dialog.height(), 460))
            splitter.setSizes([170, 600])
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        paths = dialog.selectedFiles() if accepted else []
        dialog.deleteLater()
        for path in paths:
            folder = Path(path) if mode == QFileDialog.FileMode.Directory else Path(path).parent
            self.recent_dirs = [folder] + [d for d in self.recent_dirs if d != folder]
        return paths

    def _ask_file(self, caption: str, name_filter: str) -> str:
        return next(iter(self._file_dialog(caption, name_filter)), "")

    def _ask_files(self, caption: str, name_filter: str) -> list[str]:
        return self._file_dialog(caption, name_filter, QFileDialog.FileMode.ExistingFiles)

    def _ask_directory(self, caption: str) -> str:
        return next(iter(self._file_dialog(caption, mode=QFileDialog.FileMode.Directory)), "")

    def _ask_save_file(self, caption: str, name: str, name_filter: str) -> str:
        paths = self._file_dialog(
            caption, name_filter, QFileDialog.FileMode.AnyFile, save_name=name
        )
        return next(iter(paths), "")

    # --------------------------------------------------- screen 1: parameters
    def choose_template(self) -> None:
        path = self._ask_file("ARCADE XML template", XML_FILTER)
        if path:
            self.load_template(Path(path))

    def choose_jar(self) -> None:
        path = self._ask_file("ARCADE JAR", JAR_FILTER)
        if path:
            self.jar_edit.setText(path)

    def load_template(self, path: Path, *, apply_settings: bool = True) -> bool:
        """Detect parameters and settings; return False (after telling the user) on error."""
        path = Path(path).expanduser().resolve()
        try:
            detected = xml_template.detect_parameters(path)
            sim = xml_template.read_simulation_settings(path)
        except xml_template.TemplateError as exc:
            self._error("Cannot use this template", str(exc))
            return False
        except Exception as exc:
            self._error("Cannot read this template", f"{type(exc).__name__}: {exc}")
            return False
        self.template_path = path
        # Alphabetical, so a parameter is easy to find; row i of the table is detected[i].
        self.detected = sorted(detected, key=lambda d: (d.label.lower(), d.label))
        self.template_edit.setText(str(path))
        self.template_edit.setToolTip(str(path))
        if apply_settings:
            self.set_simulation_settings(sim)
        self._fill_param_table()
        self._fill_summary(path, sim)
        self.statusBar().showMessage(
            f"Loaded {path.name}: {len(self.detected)} numeric parameters detected."
        )
        self.refresh_validation()
        return True

    def _fill_summary(self, path: Path, sim: SimulationSettings) -> None:
        try:
            owners = template_summary(path)
        except Exception:
            owners = {}
        names = {
            "population": "Populations",
            "layer": "Layers",
            "component": "Components",
            "action": "Actions",
        }
        lines = [f"<b>{path.name}</b>"]
        counts = []
        for tag, label in names.items():
            if tag in owners:
                lines.append(f"{label} ({len(owners[tag])}): {', '.join(owners[tag])}")
                n = len(owners[tag])
                counts.append(f"{n} {label.lower() if n != 1 else label.lower()[:-1]}")
        self.summary_section.set_summary(f"{path.name}: " + " · ".join(counts))
        lines.append(f"Seeds: {sim.seeds} ({sim.seed_start}–{sim.seed_start + sim.seeds - 1})")
        days = sim.ticks / TICKS_PER_DAY
        lines.append(
            f"Duration: {days:g} days ({sim.ticks} ticks), snapshots every "
            f"{sim.interval / TICKS_PER_DAY:g} days"
        )
        lines.append(f"Domain: radius {sim.radius}, margin {sim.margin}")
        n_dist = sum(1 for d in self.detected if d.ref.field)
        lines.append(f"Numeric values: {len(self.detected)} ({n_dist} from NORMAL/UNIFORM fields)")
        self.summary_label.setText("<br>".join(lines))

    def _fill_param_table(self) -> None:
        table = self.param_table
        table.blockSignals(True)
        table.setRowCount(0)
        for row, dp in enumerate(self.detected):
            table.insertRow(row)
            try:
                low, high = xml_template.default_range(dp.xml_value, dp.ref)
            except Exception:
                low, high = _fallback_range(dp.xml_value)
            tip = f"{_owner_text(dp.ref)}\n{dp.ref.key}\nIn the XML: {dp.ref.param_id} = {dp.raw_value}"
            table.setItem(row, 0, _check_item(False))
            table.setItem(row, 1, _readonly_item(dp.label))
            table.setItem(row, 2, _readonly_item(_fmt(dp.xml_value)))
            table.item(row, 2).setData(Qt.ItemDataRole.ForegroundRole, LOCKED_FG)
            for col, text in ((self.MIN_COL, _fmt(low)), (self.MAX_COL, _fmt(high))):
                item = SortItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                table.setItem(row, col, item)
            for col in range(table.columnCount()):
                table.item(row, col).setToolTip(tip)
            table.item(row, 1).setData(INDEX_ROLE, row)
        header = table.horizontalHeader()
        table.sortItems(header.sortIndicatorSection(), header.sortIndicatorOrder())
        table.blockSignals(False)
        for row in range(table.rowCount()):
            self._mark_range(row)
        table.blockSignals(False)
        self.param_box.setTitle(self._param_box_title(len(self.detected)))
        self._apply_filter()
        self._refresh_param_count()

    def _param_rows(self) -> list[tuple[int, DetectedParam]]:
        """``(table row, detected parameter)`` pairs; rows move when the table is sorted."""
        table = self.param_table
        return [
            (row, self.detected[table.item(row, 1).data(INDEX_ROLE)])
            for row in range(table.rowCount())
        ]

    def _sort_params(self, col: int) -> None:
        header = self.param_table.horizontalHeader()
        self.param_table.blockSignals(True)
        self.param_table.sortItems(col, header.sortIndicatorOrder())
        self.param_table.blockSignals(False)
        self._apply_filter()

    def _apply_filter(self) -> None:
        needle = self.filter_edit.text().strip().lower()
        for row, dp in self._param_rows():
            haystack = f"{dp.label} {dp.ref.key} {_owner_text(dp.ref)}".lower()
            self.param_table.setRowHidden(row, bool(needle) and needle not in haystack)

    def _set_visible_checks(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.param_table.blockSignals(True)
        for row in range(self.param_table.rowCount()):
            if not self.param_table.isRowHidden(row):
                self.param_table.item(row, 0).setCheckState(state)
        self.param_table.blockSignals(False)
        for row in range(self.param_table.rowCount()):
            self._mark_range(row)
        self._refresh_param_count()

    def _on_param_cell_clicked(self, row: int, col: int) -> None:
        if col == 0:
            _toggle_check(self.param_table.item(row, 0))

    def _on_param_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() in (0, self.MIN_COL, self.MAX_COL):
            self._mark_range(item.row())
        self._refresh_param_count()
        self.refresh_validation()

    def _mark_range(self, row: int) -> bool:
        """Lock Min/Max unless the row is ticked; mark them red when Min >= Max."""
        low = _parse_float(self.param_table.item(row, self.MIN_COL).text())
        high = _parse_float(self.param_table.item(row, self.MAX_COL).text())
        ok = low is not None and high is not None and low < high
        checked = self._is_checked(row)
        self.param_table.blockSignals(True)
        for col in (self.MIN_COL, self.MAX_COL):
            item = self.param_table.item(row, col)
            item.setData(Qt.ItemDataRole.BackgroundRole, None if ok else INVALID_BG)
            _set_unlocked(item, checked)
        self.param_table.blockSignals(False)
        return ok

    def _is_checked(self, row: int) -> bool:
        return self.param_table.item(row, 0).checkState() == Qt.CheckState.Checked

    def _refresh_param_count(self) -> None:
        n = sum(1 for row in range(self.param_table.rowCount()) if self._is_checked(row))
        self.param_count_label.setText(f"{n} perturbed")

    def selected_parameters(self) -> tuple[list[ParameterSpec], list[str]]:
        params: list[ParameterSpec] = []
        problems: list[str] = []
        rows = sorted(
            self._param_rows(), key=lambda pair: self.param_table.item(pair[0], 1).data(INDEX_ROLE)
        )
        for row, dp in rows:  # in alphabetical order, whatever the table's sort
            if not self._is_checked(row):
                continue
            low = _parse_float(self.param_table.item(row, self.MIN_COL).text())
            high = _parse_float(self.param_table.item(row, self.MAX_COL).text())
            if low is None or high is None:
                problems.append(f"{dp.label}: Min and Max must be numbers.")
                continue
            params.append(ParameterSpec(dp.ref.key, dp.label, dp.xml_value, low, high))
        return params, problems

    def apply_parameters(self, params: Sequence[ParameterSpec]) -> list[str]:
        """Tick and set ranges for ``params``; return labels absent from the template."""
        rows = {dp.ref.key: row for row, dp in self._param_rows()}
        self.param_table.blockSignals(True)
        for row in range(self.param_table.rowCount()):
            self.param_table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
        missing = []
        for p in params:
            row = rows.get(p.key)
            if row is None:
                missing.append(p.label)
                continue
            self.param_table.item(row, 0).setCheckState(Qt.CheckState.Checked)
            self.param_table.item(row, self.MIN_COL).setText(_fmt(p.min))
            self.param_table.item(row, self.MAX_COL).setText(_fmt(p.max))
        self.param_table.blockSignals(False)
        for row in range(self.param_table.rowCount()):
            self._mark_range(row)
        self._refresh_param_count()
        return missing

    # ---------------------------------------------------------------- screen 2
    def _build_screen2(self) -> QWidget:
        root, layout = self._content(
            STAGE_NAMES[1],
            "Tick the statistics the calibration should match (each metric's median or SD "
            f"across seeds) and enter their targets. {REQUIRED_NOTE}",
        )
        builtin_box = QGroupBox("Built-in metrics: tick at least one and enter its target *")
        builtin_layout = QVBoxLayout(builtin_box)
        self.builtin_table = MetricTable()
        self.builtin_table.setWordWrap(False)  # one line per metric; hover for the rest
        self.builtin_table.itemChanged.connect(self._refresh_metric_count)
        builtin_layout.addWidget(self.builtin_table)
        layout.addWidget(builtin_box)

        self.custom_section = CollapsibleSection("Custom metrics")
        self.custom_section.set_summary("none")
        custom_layout = QVBoxLayout(self.custom_section.body)
        custom_layout.setContentsMargins(8, 0, 8, 4)
        help_label = QLabel(CUSTOM_HELP_SHORT)
        help_label.setToolTip(CUSTOM_HELP)
        help_label.setStyleSheet("color: #555;")
        custom_layout.addWidget(help_label)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("Custom metrics file"))
        self.custom_edit = QLineEdit()
        self.custom_edit.setReadOnly(True)
        self.custom_edit.setPlaceholderText("a .py file with one function per metric")
        file_row.addWidget(self.custom_edit, 1)
        for text, handler in (
            ("Browse…", self.choose_custom_file),
            ("New file with examples…", self.new_custom_file),
            ("Reload", self.reload_custom_file),
            ("Clear", self.clear_custom_file),
        ):
            button = QPushButton(text)
            button.setStyleSheet(SMALL_BUTTON_STYLE)
            button.clicked.connect(handler)
            file_row.addWidget(button)
        custom_layout.addLayout(file_row)
        code_row = QHBoxLayout()
        code_row.addWidget(QLabel("Analysis code"))
        self.code_edit = QLineEdit()
        self.code_edit.setReadOnly(True)
        self.code_edit.setPlaceholderText(
            "your own .py files or package folders that the custom metrics import"
        )
        code_row.addWidget(self.code_edit, 1)
        for text, handler in (
            ("Add file…", self.add_code_file),
            ("Add folder…", self.add_code_folder),
            ("Clear", self.clear_analysis_code),
        ):
            button = QPushButton(text)
            button.setStyleSheet(SMALL_BUTTON_STYLE)
            button.clicked.connect(handler)
            code_row.addWidget(button)
        custom_layout.addLayout(code_row)
        self.custom_status = QLabel("No custom metrics file.")
        self.custom_status.setWordWrap(True)
        custom_layout.addWidget(self.custom_status)
        self.custom_table = MetricTable()
        self.custom_table.setMinimumHeight(60)
        self.custom_table.setMaximumHeight(110)  # mostly empty: keep the room for built-ins
        self.custom_table.itemChanged.connect(self._refresh_metric_count)
        custom_layout.addWidget(self.custom_table)
        test_row = QHBoxLayout()
        self.test_button = QPushButton("Test on sample output…")
        self.test_button.setToolTip(
            "Pick one ARCADE particle output folder (the folder holding the "
            "*.CELLS.json / *.LOCATIONS.json files) and run every custom metric on each seed."
        )
        self.test_button.clicked.connect(self.test_custom_metrics)
        test_row.addWidget(self.test_button)
        self.test_status = QLabel()
        test_row.addWidget(self.test_status, 1)
        custom_layout.addLayout(test_row)
        layout.addWidget(self.custom_section)
        self.metric_count_label = QLabel()
        layout.addWidget(self.metric_count_label)
        layout.addStretch(1)
        return root

    def _load_builtin_metrics(self) -> None:
        try:
            infos = metrics_plugin.builtin_metrics()
        except Exception as exc:
            infos = []
            self.statusBar().showMessage(f"Built-in metrics unavailable: {exc!r}")
        table = self.builtin_table
        table.set_metrics([(m.name, m.unit, m.description) for m in infos])
        table.resizeRowsToContents()
        # As tall as its rows (no empty space below); scrolls only on a small screen.
        table.setFixedHeight(
            table.horizontalHeader().sizeHint().height()
            + table.verticalHeader().length()
            + 2 * table.frameWidth()
        )
        self._refresh_metric_count()

    def _refresh_metric_count(self, *_args) -> None:
        n = self.builtin_table.checked_count() + self.custom_table.checked_count()
        self.metric_count_label.setText(f"{n} target statistics selected in total")

    def choose_custom_file(self) -> None:
        path = self._ask_file("Custom metrics file", PY_FILTER)
        if path:
            self.load_custom_file(Path(path))

    def new_custom_file(self) -> None:
        path = self._ask_save_file("New custom metrics file", "custom_metrics.py", PY_FILTER)
        if not path:
            return
        try:
            metrics_plugin.write_custom_metrics_template(Path(path))
        except Exception as exc:
            self._error("Cannot write the example file", f"{type(exc).__name__}: {exc}")
            return
        if self.load_custom_file(Path(path)):
            QMessageBox.information(
                self,
                "Custom metrics file created",
                f"Wrote an example to\n{path}\n\nOpen it in your editor, write one function "
                "per metric, save, then click Reload.",
            )

    def reload_custom_file(self) -> None:
        if self.custom_file is None:
            self.statusBar().showMessage("No custom metrics file to reload.")
            return
        self.load_custom_file(self.custom_file)

    def clear_custom_file(self) -> None:
        self.custom_file = None
        self.custom_error = None
        self.custom_edit.clear()
        self.custom_table.set_metrics([])
        self.custom_status.setText("No custom metrics file.")
        self.custom_section.set_summary("none")
        self._refresh_metric_count()

    def add_code_file(self) -> None:
        paths = self._ask_files("Analysis code (.py files)", PY_FILTER)
        self.set_analysis_code(self.analysis_code + [Path(p) for p in paths])

    def add_code_folder(self) -> None:
        folder = self._ask_directory("Analysis code (a package folder)")
        if folder:
            self.set_analysis_code(self.analysis_code + [Path(folder)])

    def clear_analysis_code(self) -> None:
        self.set_analysis_code([])

    def set_analysis_code(self, paths: Sequence[Path]) -> None:
        """Show the analysis code paths and reload the custom file so imports resolve."""
        unique: list[Path] = []
        for path in paths:
            resolved = Path(path).expanduser().resolve()
            if resolved not in unique:
                unique.append(resolved)
        self.analysis_code = unique
        text = "; ".join(str(p) for p in unique)
        self.code_edit.setText(text)
        self.code_edit.setToolTip(text.replace("; ", "\n"))
        if self.custom_file is not None:
            self.load_custom_file(self.custom_file)
        else:
            self.refresh_validation()

    def load_custom_file(self, path: Path) -> bool:
        path = Path(path).expanduser().resolve()
        self.custom_file = path
        self.custom_edit.setText(str(path))
        self.custom_edit.setToolTip(str(path))
        try:
            functions = metrics_plugin.load_custom_metrics(path, self.analysis_code)
        except Exception as exc:
            self.custom_error = str(exc)
            self.custom_status.setStyleSheet("color: #b00020;")
            self.custom_status.setText(f"Cannot load {path.name}: {exc}")
            self.custom_section.set_summary(f"{path.name} does not load")
            self.custom_table.set_metrics([])
            self._refresh_metric_count()
            return False
        self.custom_error = None
        rows = []
        for name, func in functions.items():
            doc = (getattr(func, "__doc__", None) or "").strip().splitlines()
            rows.append((name, "", doc[0] if doc else "custom function"))
        self.custom_table.set_metrics(rows)
        self.custom_status.setStyleSheet("color: #2d6a2d;")
        self.custom_status.setText(
            f"{len(rows)} metric function(s) in {path.name}: {', '.join(functions)}"
        )
        self.custom_section.set_summary(f"{len(rows)} function(s) in {path.name}")
        self._refresh_metric_count()
        return True

    def test_custom_metrics(self) -> None:
        if self.custom_file is None or self.custom_error:
            self._error("No usable custom metrics", "Load a custom metrics file first.")
            return
        folder = self._ask_directory("ARCADE particle output folder")
        if folder:
            self.start_metric_test(Path(folder))

    def start_metric_test(self, folder: Path) -> None:
        assert self.custom_file is not None
        self.test_button.setEnabled(False)
        self.test_status.setText(f"Testing on {folder.name}…")
        worker = CustomMetricTestWorker(folder, self.custom_file, self.analysis_code)
        worker.succeeded.connect(lambda results: self._metric_test_done(folder, results))
        worker.failed.connect(self._metric_test_failed)
        worker.finished.connect(lambda: self.test_button.setEnabled(True))
        self.test_worker = worker
        worker.start()

    def _metric_test_done(self, folder: Path, results: list) -> None:
        n_err = sum(len(r.errors) for r in results)
        self.test_status.setText(
            f"Tested {len(results)} metric(s) on {folder.name}: {n_err} seed error(s)."
        )
        MetricTestDialog(self, folder, results).exec()

    def _metric_test_failed(self, details: str) -> None:
        self.test_status.setText("Test failed.")
        self._error("Custom metric test failed", details)

    # ---------------------------------------------------------------- screen 3
    def _build_screen3(self) -> QWidget:
        root, layout = self._content(
            STAGE_NAMES[2],
            f"Choose where to write the run directory and where it runs. {REQUIRED_NOTE}",
        )
        layout.addWidget(self._build_output_box())
        layout.addWidget(self._build_cluster_box())
        layout.addWidget(self._build_resources_section())
        layout.addWidget(self._build_hyper_box())
        layout.addWidget(self._build_layout_section())
        layout.addWidget(self._build_export_box())
        layout.addStretch(1)
        self._apply_run_mode()
        self._update_command()
        return root

    def _build_output_box(self) -> QGroupBox:
        box = QGroupBox("Output")
        grid = QGridLayout(box)
        grid.setColumnStretch(1, 1)
        self.run_dir_edit = self._path_row(grid, 0, "Run directory *", self.choose_run_dir)
        self.run_dir_edit.setPlaceholderText("folder to create, e.g. ~/runs/my_calibration")
        self.run_dir_edit.setToolTip(
            "Browse picks the folder to put the run in and suggests a new run name inside "
            "it; type or paste a path to use it as is."
        )
        self.run_dir_edit.textChanged.connect(self._update_command)
        self.run_dir_edit.textChanged.connect(self.refresh_validation)
        grid.addWidget(QLabel("Run on"), 1, 0)
        mode_row = QHBoxLayout()
        self.run_slurm_radio = QRadioButton("Slurm cluster (e.g. Hyak)")
        self.run_local_radio = QRadioButton("This computer")
        self.run_slurm_radio.setChecked(True)
        mode_row.addWidget(self.run_slurm_radio)
        mode_row.addWidget(self.run_local_radio)
        mode_row.addStretch(1)
        grid.addLayout(mode_row, 1, 1, 1, 2)
        self.run_slurm_radio.toggled.connect(self._apply_run_mode)
        return box

    def _build_cluster_box(self) -> QGroupBox:
        self.cluster_box = QGroupBox("Slurm cluster")
        self.cluster_box.setToolTip(SLURM_NOTE)
        form = QFormLayout(self.cluster_box)
        defaults = ClusterSettings()
        self.account_edit = QLineEdit(defaults.account)
        self.account_edit.setPlaceholderText("your Slurm account (on Hyak: hyakalloc)")
        self.cluster_user_edit = QLineEdit(defaults.user)
        self.cluster_user_edit.setPlaceholderText(
            "your folder under /gscratch/<account>/ (where ded_env lives), e.g. your NetID"
        )
        self.partition_edit = QLineEdit(defaults.partition)
        self.partition_edit.setPlaceholderText("e.g. compute (blank: the account's default)")
        # Prefilled with the README's Hyak setup; follows the Account field until edited.
        self._auto_env = default_env_setup(defaults.account, defaults.user)
        self.env_edit = QPlainTextEdit(defaults.env_setup or self._auto_env)
        self.env_edit.setPlaceholderText(ENV_PLACEHOLDER)
        self.env_edit.setFixedHeight(58)
        self.env_edit.setStyleSheet("QPlainTextEdit { font-family: Menlo, Consolas, monospace; }")
        self.env_edit.setToolTip(ENV_NOTE)
        self.env_edit.textChanged.connect(self.refresh_validation)
        self.account_edit.textChanged.connect(self._follow_cluster_fields)
        self.cluster_user_edit.textChanged.connect(self._follow_cluster_fields)
        for label, widget in (
            ("Account *", self.account_edit),
            ("Cluster folder (/gscratch/<account>/…)", self.cluster_user_edit),
            ("Partition", self.partition_edit),
            ("Environment setup (env.sh)", self.env_edit),
        ):
            form.addRow(label, widget)
            if isinstance(widget, QLineEdit):
                widget.textChanged.connect(self.refresh_validation)
        return self.cluster_box

    def _build_resources_section(self) -> CollapsibleSection:
        self.resources_section = CollapsibleSection("Resources")
        form = QFormLayout(self.resources_section.body)
        form.setContentsMargins(8, 0, 8, 4)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.resources_form = form
        defaults, hp = ClusterSettings(), Hyperparameters()
        self.cpu_spin = QSpinBox()
        self.cpu_spin.setRange(1, 4096)
        self.cpu_spin.setValue(hp.n_cpu)
        self.cpu_spin.setToolTip(CPU_NOTE)
        self.total_cpus_spin = QSpinBox()
        self.total_cpus_spin.setRange(1, 1_000_000)
        self.total_cpus_spin.setValue(defaults.total_cpus)
        self.total_cpus_spin.setToolTip(TOTAL_CPUS_NOTE)
        self.node_count_label = QLabel()
        self.node_count_label.setStyleSheet("color: #555;")
        total_row = QWidget()
        total_layout = QHBoxLayout(total_row)
        total_layout.setContentsMargins(0, 0, 0, 0)
        total_layout.addWidget(self.total_cpus_spin)
        total_layout.addWidget(self.node_count_label, 1)
        self.mem_edit = QLineEdit(defaults.mem_per_cpu)
        self.java_xmx_edit = QLineEdit(DEFAULT_JAVA_XMX or "")
        self.java_xmx_edit.setPlaceholderText(f"e.g. {EXAMPLE_JAVA_XMX} (blank = JVM default)")
        self.java_xmx_edit.setToolTip(JAVA_XMX_NOTE)
        self.task_time_edit = QLineEdit(defaults.task_time)
        self.job_time_edit = QLineEdit(defaults.job_time)
        self.cpu_label = QLabel("CPUs per node")
        form.addRow(self.cpu_label, self.cpu_spin)
        for label, widget in (
            ("Total CPUs at once", total_row),
            ("Memory per CPU", self.mem_edit),
            ("Java heap per simulation (-Xmx)", self.java_xmx_edit),
            ("Time limit, one node job", self.task_time_edit),
            ("Time limit, one-node run (slurm_one_node.sh)", self.job_time_edit),
        ):
            form.addRow(label, widget)
        # Rows that only matter on Slurm (hidden for Run on: This computer).
        self._slurm_only_rows = (total_row, self.mem_edit, self.task_time_edit, self.job_time_edit)
        for edit in (self.mem_edit, self.java_xmx_edit, self.task_time_edit, self.job_time_edit):
            edit.textChanged.connect(self.refresh_validation)
        for spin in (self.cpu_spin, self.total_cpus_spin):
            spin.valueChanged.connect(self._update_node_count)
            spin.valueChanged.connect(self.refresh_validation)
        self._update_node_count()
        return self.resources_section

    def _build_hyper_box(self) -> CollapsibleSection:
        self.hyper_section = CollapsibleSection("DED settings")
        self.hyper_section.setToolTip(DED_NOTE)
        form = QFormLayout(self.hyper_section.body)
        form.setContentsMargins(8, 0, 8, 4)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        hp = Hyperparameters()

        def spin(value: int, low: int, high: int) -> QSpinBox:
            widget = QSpinBox()
            widget.setRange(low, high)
            widget.setValue(value)
            widget.valueChanged.connect(self.refresh_validation)
            return widget

        self.particles_spin = spin(hp.n_particles, 2, 10_000_000)
        self.generations_spin = spin(hp.n_generations, 1, 1000)
        self.trees_spin = spin(hp.n_trees, 1, 100_000)
        self.leaf_spin = spin(hp.min_samples_leaf, 1, 100_000)
        self.random_state_spin = spin(hp.random_state, 0, 2**31 - 1)
        # subsample_ratio and the forest type are fixed by the current DRF implementation
        # (see Hyperparameters); they are kept in hidden_hyper, not shown.
        for label, widget in (
            ("Particles per generation", self.particles_spin),
            ("Generations", self.generations_spin),
            ("Trees (n_trees)", self.trees_spin),
            ("min_samples_leaf", self.leaf_spin),
            ("random_state", self.random_state_spin),
        ):
            form.addRow(label, widget)
        defaults_note = QLabel(DED_DEFAULTS_NOTE)
        defaults_note.setWordWrap(True)
        defaults_note.setStyleSheet("color: #555;")
        form.addRow(defaults_note)
        return self.hyper_section

    def _build_layout_section(self) -> CollapsibleSection:
        self.layout_section = CollapsibleSection("Run directory contents")
        self.layout_section.setToolTip(
            "Export writes run_spec.json, template.xml, the JAR (if copied), custom_metrics.py "
            "and your analysis code (if used), run.sh, env.sh, the Slurm scripts and "
            "README.txt. The run fills the two subfolders."
        )
        grid = QGridLayout(self.layout_section.body)
        grid.setContentsMargins(8, 0, 8, 4)
        grid.setColumnStretch(1, 1)
        paths = RunPaths()
        self.input_dir_edit = QLineEdit(paths.input_dir)
        self.output_dir_edit = QLineEdit(paths.output_dir)
        for row, (label, edit) in enumerate(
            (
                ("ARCADE input subfolder", self.input_dir_edit),
                ("ARCADE output subfolder", self.output_dir_edit),
            )
        ):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            edit.textChanged.connect(self.refresh_validation)
        self.copy_jar_check = QCheckBox(
            "Copy the ARCADE JAR into the run directory (needed to run it on another computer)"
        )
        self.copy_jar_check.setChecked(True)
        self.copy_jar_check.toggled.connect(self.refresh_validation)
        grid.addWidget(self.copy_jar_check, 2, 0, 1, 2)
        return self.layout_section

    def _build_export_box(self) -> QGroupBox:
        export_box = QGroupBox("Check and export")
        export_layout = QVBoxLayout(export_box)
        self.validation_list = QListWidget()
        self.validation_list.setWordWrap(True)
        export_layout.addWidget(self.validation_list)
        action_row = QHBoxLayout()
        self.export_status = QLabel("Not exported yet.")
        self.export_status.setWordWrap(True)
        action_row.addWidget(self.export_status, 1)
        self.dry_run_button = QPushButton("Dry run")
        self.dry_run_button.setToolTip(
            "Check the exported run directory (Java, JAR, template, metrics) and show the "
            "plan, as run.sh --dry-run does. Export first."
        )
        self.dry_run_button.setEnabled(False)
        self.dry_run_button.clicked.connect(self.dry_run)
        action_row.addWidget(self.dry_run_button)
        self.export_button = QPushButton("Export run directory")
        self.export_button.setStyleSheet(PRIMARY_STYLE)
        self.export_button.clicked.connect(self.export_run_dir)
        action_row.addWidget(self.export_button)
        export_layout.addLayout(action_row)
        command_row = QHBoxLayout()
        command_row.addWidget(QLabel("Then run:"))
        self.command_edit = QLineEdit()
        self.command_edit.setReadOnly(True)
        self.command_edit.setStyleSheet(
            "QLineEdit { font-family: Menlo, Consolas, monospace; background: #fbfbfb; }"
        )
        command_row.addWidget(self.command_edit, 1)
        copy = QPushButton("Copy")
        copy.setStyleSheet(SMALL_BUTTON_STYLE)
        copy.clicked.connect(self._copy_command)
        command_row.addWidget(copy)
        export_layout.addLayout(command_row)
        self.run_note = QLabel()
        self.run_note.setWordWrap(True)
        self.run_note.setStyleSheet("color: #555;")
        export_layout.addWidget(self.run_note)
        return export_box

    def runs_on_slurm(self) -> bool:
        return self.run_slurm_radio.isChecked()

    def set_runs_on_slurm(self, on_slurm: bool) -> None:
        (self.run_slurm_radio if on_slurm else self.run_local_radio).setChecked(True)
        self._apply_run_mode()

    def _apply_run_mode(self, *_args) -> None:
        """Show the Slurm fields only when the run goes to a cluster."""
        if not hasattr(self, "run_note"):
            return
        on_slurm = self.runs_on_slurm()
        self.cluster_box.setVisible(on_slurm)
        for widget in self._slurm_only_rows:
            self.resources_form.setRowVisible(widget, on_slurm)
        self.cpu_label.setText("CPUs per node" if on_slurm else "CPUs to use")
        self.run_note.setText(SLURM_RUN_NOTE if on_slurm else LOCAL_RUN_NOTE)
        self.refresh_validation()

    def _update_node_count(self, *_args) -> None:
        per_node = self.cpu_spin.value()
        nodes = ClusterSettings(total_cpus=self.total_cpus_spin.value()).n_nodes(per_node)
        self.node_count_label.setText(
            f"= up to {nodes} node{'s' if nodes != 1 else ''} x {per_node} CPUs per generation"
        )

    def _update_section_summaries(self) -> None:
        heap = self.java_xmx_edit.text().strip() or "JVM default"
        if self.runs_on_slurm():
            self.resources_section.set_summary(
                f"{self.cpu_spin.value()} CPUs per node · {self.total_cpus_spin.value()} at "
                f"once · {self.mem_edit.text().strip() or '?'} per CPU · heap {heap} · "
                f"{self.task_time_edit.text().strip() or '?'} per node job"
            )
        else:
            self.resources_section.set_summary(f"{self.cpu_spin.value()} CPUs · heap {heap}")
        hp = self.hyperparameters()
        size = f"{hp.n_particles} particles x {hp.n_generations} generations"
        paper = Hyperparameters(n_cpu=hp.n_cpu, rf_type=hp.rf_type, criterion=hp.criterion)
        self.hyper_section.set_summary(
            f"paper defaults: {size}" if hp == paper else f"{size}, {hp.n_trees} trees"
        )
        copy = "JAR copied" if self.copy_jar_check.isChecked() else "JAR not copied"
        self.layout_section.set_summary(
            f"{self.input_dir_edit.text().strip()}/ and {self.output_dir_edit.text().strip()}/ "
            f"· {copy}"
        )

    def _mark_sections(self, problems: Sequence[str]) -> None:
        """Unfold and mark red each folded section that holds an invalid field."""
        text = " ".join(problems).lower()
        for section, words in (
            (
                self.resources_section,
                (
                    "java heap",
                    "memory per cpu",
                    "mem per cpu",
                    "job time",
                    "task time",
                    "total cpus",
                ),
            ),
            (self.hyper_section, ("number of particles", "number of generations", "subsample")),
            (self.layout_section, ("subfolder", "cannot be copied")),
            (self.custom_section, ("custom metrics file",)),
        ):
            section.set_problem(any(word in text for word in words))

    def _follow_cluster_fields(self, *_args) -> None:
        """Keep the prefilled env.sh path in step with Account and Cluster folder until
        the user edits it."""
        if self.env_edit.toPlainText().strip() != self._auto_env:
            return
        self._auto_env = default_env_setup(self.account_edit.text(), self.cluster_user_edit.text())
        self.env_edit.setPlainText(self._auto_env)

    def cluster_settings(self) -> ClusterSettings:
        """The Slurm fields (kept, but not checked, when the run is on this computer)."""
        return ClusterSettings(
            account=self.account_edit.text().strip(),
            user=self.cluster_user_edit.text().strip(),
            partition=self.partition_edit.text().strip(),
            env_setup=self.env_edit.toPlainText().strip(),
            total_cpus=self.total_cpus_spin.value(),
            job_time=self.job_time_edit.text().strip(),
            task_time=self.task_time_edit.text().strip(),
            mem_per_cpu=self.mem_edit.text().strip(),
            use_slurm=self.runs_on_slurm(),
        )

    def set_cluster_settings(self, cluster: ClusterSettings) -> None:
        """Fill the Slurm fields and the Run on choice."""
        self._auto_env = ""  # a loaded run keeps its own env.sh lines
        self.account_edit.setText(cluster.account)
        self.cluster_user_edit.setText(cluster.user)
        self.partition_edit.setText(cluster.partition)
        self.env_edit.setPlainText(cluster.env_setup)
        self.total_cpus_spin.setValue(int(cluster.total_cpus))
        self.job_time_edit.setText(cluster.job_time)
        self.task_time_edit.setText(cluster.task_time)
        self.mem_edit.setText(cluster.mem_per_cpu)
        self.set_runs_on_slurm(cluster.use_slurm)

    def choose_run_dir(self) -> None:
        folder = self._ask_directory("Folder to put the run directory in")
        if folder:
            run_dir = self.suggest_run_dir(Path(folder))
            self.run_dir_edit.setText(str(run_dir))
            if run_dir != Path(folder):
                self.statusBar().showMessage(
                    f"Run directory: a new folder {run_dir.name} in {folder} (edit the name "
                    "if you like).",
                    8000,
                )

    def suggest_run_dir(self, folder: Path) -> Path:
        """``folder`` itself if it is empty or holds a run, else a new run folder in it."""
        folder = Path(folder)
        if (folder / SPEC_FILENAME).is_file() or (folder.is_dir() and not any(folder.iterdir())):
            return folder
        stem = self.template_path.stem if self.template_path is not None else "run"
        base = f"{stem}_{date.today():%Y%m%d}"
        candidate, n = folder / base, 2
        while candidate.exists():
            candidate, n = folder / f"{base}_{n}", n + 1
        return candidate

    def _run_dir(self) -> Optional[Path]:
        text = self.run_dir_edit.text().strip()
        return Path(text).expanduser().resolve() if text else None

    def _update_command(self) -> None:
        run_dir = self._run_dir()
        self.command_edit.setText(export.run_command(run_dir or Path("<run_dir>")))
        self.command_edit.setCursorPosition(0)
        self.command_edit.setToolTip(self.command_edit.text())

    def _copy_command(self) -> None:
        QGuiApplication.clipboard().setText(self.command_edit.text())
        self.statusBar().showMessage("Command copied to the clipboard.", 4000)

    def hyperparameters(self) -> Hyperparameters:
        return Hyperparameters(
            n_particles=self.particles_spin.value(),
            n_generations=self.generations_spin.value(),
            n_trees=self.trees_spin.value(),
            min_samples_leaf=self.leaf_spin.value(),
            subsample_ratio=self.hidden_hyper.subsample_ratio,
            random_state=self.random_state_spin.value(),
            n_cpu=self.cpu_spin.value(),
            rf_type=self.hidden_hyper.rf_type,
            criterion=self.hidden_hyper.criterion,
        )

    def set_hyperparameters(self, hp: Hyperparameters) -> None:
        self.hidden_hyper = hp
        self.particles_spin.setValue(hp.n_particles)
        self.generations_spin.setValue(hp.n_generations)
        self.trees_spin.setValue(hp.n_trees)
        self.leaf_spin.setValue(hp.min_samples_leaf)
        self.random_state_spin.setValue(hp.random_state)
        self.cpu_spin.setValue(hp.n_cpu)

    # ------------------------------------------------------------ spec + export
    def collect_spec(self) -> tuple[Optional[RunSpec], list[str], list[str]]:
        """Current GUI state as a RunSpec (source paths) plus blocking problems and warnings."""
        problems: list[str] = []
        warnings: list[str] = []
        if self.template_path is None:
            problems.append("Choose an ARCADE XML template (Screen 1).")
        jar = self.jar_edit.text().strip()
        if not jar:
            problems.append("Set the ARCADE JAR path (Screen 1).")
        elif not Path(jar).expanduser().is_file():
            if self.copy_jar_check.isChecked():
                problems.append(
                    "The ARCADE JAR does not exist on this computer, so it cannot be copied "
                    "into the run directory. Fix the path, or untick the copy option and set "
                    "jar_path in run_spec.json where the run executes."
                )
            else:
                warnings.append(
                    "The ARCADE JAR does not exist on this computer; fine if the run executes "
                    "elsewhere, but check jar_path there."
                )
        params, param_problems = self.selected_parameters()
        problems += param_problems
        builtin, builtin_problems = self.builtin_table.selected("builtin")
        custom, custom_problems = self.custom_table.selected("custom")
        problems += builtin_problems + custom_problems
        if self.custom_file is not None and self.custom_error:
            msg = f"Custom metrics file does not load: {self.custom_error}"
            (problems if custom else warnings).append(msg)
        if self._run_dir() is None:
            problems.append("Choose a run directory.")
        if self.runs_on_slurm() and not self.account_edit.text().strip():
            problems.append(
                "Enter your Slurm account (on Hyak: hyakalloc), or choose Run on: This computer."
            )
        in_dir = self.input_dir_edit.text().strip()
        out_dir = self.output_dir_edit.text().strip()
        if not in_dir or not out_dir:
            problems.append("Input and output subfolder names must not be empty.")
        elif in_dir == out_dir:
            problems.append("Input and output subfolders must differ.")
        spec = export.build_spec(
            template_path=self.template_path or "",
            jar_path=jar,
            simulation=self.simulation_settings(),
            parameters=params,
            metrics=builtin + custom,
            hyperparameters=self.hyperparameters(),
            paths=RunPaths(input_dir=in_dir, output_dir=out_dir),
            custom_metrics_file=self.custom_file,
            cluster=self.cluster_settings(),
            analysis_code=self.analysis_code,
            java_xmx=self.java_xmx_edit.text().strip() or None,
        )
        for problem in spec.validate():
            if problem not in problems:
                problems.append(problem)
        order_problems, order_warnings = constraints.order_problems(
            params, constraints.uniform_order_constraints(params, self.detected)
        )
        problems += order_problems
        warnings += order_warnings + constraints.simulation_warnings(spec.simulation)
        if self.runs_on_slurm():
            warnings += env_setup_warnings(spec.cluster.env_setup)
        return spec, problems, warnings

    def refresh_validation(self, *_args) -> None:
        if not hasattr(self, "validation_list"):
            return
        spec, problems, warnings = self.collect_spec()
        self._update_section_summaries()
        self._mark_sections(problems)
        self.validation_list.clear()
        for text in problems:
            item = QListWidgetItem(f"✗  {text}")
            item.setForeground(QColor("#b00020"))
            self.validation_list.addItem(item)
        for text in warnings:
            item = QListWidgetItem(f"⚠  {text}")
            item.setForeground(QColor("#8a5a00"))
            self.validation_list.addItem(item)
        if not problems and spec is not None:
            item = QListWidgetItem(
                f"✓  Ready to export: {len(spec.parameters)} parameters, "
                f"{len(spec.metrics)} target statistics, {spec.hyperparameters.n_particles} "
                f"particles x {spec.hyperparameters.n_generations} generations x "
                f"{spec.simulation.seeds} seeds."
            )
            item.setForeground(QColor("#2d6a2d"))
            self.validation_list.addItem(item)
        self._fit_validation_list()

    def _fit_validation_list(self) -> None:
        """As tall as its lines, up to the maximum (then it scrolls)."""
        lst = self.validation_list
        rows = sum(max(lst.sizeHintForRow(r), 0) for r in range(lst.count()))
        lst.setFixedHeight(min(90, rows + 2 * lst.frameWidth() + 4))

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        if hasattr(self, "validation_list"):
            self._fit_validation_list()  # wrapped lines change with the width

    def export_run_dir(self) -> Optional[Path]:
        spec, problems, _ = self.collect_spec()
        self.refresh_validation()
        if problems or spec is None or self.template_path is None:
            self.go_to(2)
            self._error("Cannot export yet", "Fix these first:\n- " + "\n- ".join(problems))
            return None
        run_dir = self._run_dir()
        assert run_dir is not None
        custom = self.custom_file if self.custom_file and not self.custom_error else None
        copy_jar = self.copy_jar_check.isChecked()
        try:
            try:
                spec_path = export.export_run(
                    spec, run_dir, self.template_path, custom, copy_jar=copy_jar
                )
            except export.RunDirConflict as exc:
                answer = QMessageBox.question(
                    self,
                    "Overwrite run directory?",
                    f"{exc}\n\nOverwrite its run_spec.json, template.xml and scripts (run.sh, "
                    "env.sh, slurm_run.sh, slurm_array.sh, README.txt)?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return None
                spec_path = export.export_run(
                    spec, run_dir, self.template_path, custom, overwrite=True, copy_jar=copy_jar
                )
        except Exception as exc:
            self._error("Export failed", f"{type(exc).__name__}: {exc}")
            return None
        self.last_export = spec_path
        self.dry_run_button.setEnabled(True)
        self._update_command()
        self.export_status.setText(f"Exported to {spec_path.parent}.")
        self.export_status.setStyleSheet("color: #2d6a2d; font-weight: bold;")
        self.statusBar().showMessage(f"Exported {spec_path}")
        return spec_path

    def dry_run(self) -> Optional[bool]:
        """Run the ``--dry-run`` checks on the last export and show the report."""
        if self.last_export is None:
            return None
        from inverse_design.gui import run as gui_run  # heavy imports; only when needed
        from inverse_design.gui.spec import load_spec

        try:
            ok, text = gui_run.dry_run_report(load_spec(self.last_export))
        except Exception as exc:
            ok, text = False, f"{type(exc).__name__}: {exc}"
        self.last_dry_run = (ok, text)
        TextReportDialog(self, "Dry run: " + ("OK" if ok else "problems found"), text).exec()
        self.statusBar().showMessage(
            "Dry run OK." if ok else "Dry run found problems; see the report.", 6000
        )
        return ok

    def choose_run_spec(self) -> None:
        path = self._ask_file("Open run_spec.json", SPEC_FILTER)
        if path:
            self.load_run_spec(Path(path))

    def load_run_spec(self, path: Path) -> bool:
        """Repopulate every screen from an exported run_spec.json."""
        try:
            spec = export.load_run(path)
        except Exception as exc:
            self._error("Cannot open run spec", f"{type(exc).__name__}: {exc}")
            return False
        template = spec.resolve(spec.template_path)
        if template is None or not self.load_template(template, apply_settings=False):
            return False
        self.set_simulation_settings(spec.simulation)
        self.jar_edit.setText(str(spec.resolve(spec.jar_path)) if spec.jar_path else "")
        self.copy_jar_check.setChecked(
            bool(spec.jar_path) and not Path(spec.jar_path).is_absolute()
        )
        missing = self.apply_parameters(spec.parameters)
        self.analysis_code = [p for p in map(spec.resolve, spec.analysis_code) if p is not None]
        self.code_edit.setText("; ".join(str(p) for p in self.analysis_code))
        custom_path = spec.resolve(spec.custom_metrics_file)
        if custom_path is not None:
            self.load_custom_file(custom_path)
        else:
            self.clear_custom_file()
        missing += self.builtin_table.apply([m for m in spec.metrics if m.source == "builtin"])
        missing += self.custom_table.apply([m for m in spec.metrics if m.source == "custom"])
        self._refresh_metric_count()
        self.set_hyperparameters(spec.hyperparameters)
        self.set_cluster_settings(spec.cluster)
        self.java_xmx_edit.setText(spec.java_xmx or "")
        self.input_dir_edit.setText(spec.paths.input_dir)
        self.output_dir_edit.setText(spec.paths.output_dir)
        if spec.base_dir is not None:
            self.run_dir_edit.setText(str(spec.base_dir))
            self.export_status.setText(
                f"Opened the run in {spec.base_dir}; export again to save changes."
            )
        self.last_export = Path(path).expanduser().resolve()
        self.dry_run_button.setEnabled(True)
        self.refresh_validation()
        if missing:
            self._error(
                "Some entries were not found",
                "These parameters/metrics from the run spec are not available and were "
                "skipped:\n- " + "\n- ".join(missing),
            )
        self.statusBar().showMessage(f"Opened {path}")
        return True

    def _error(self, title: str, message: str) -> None:
        self.statusBar().showMessage(f"{title}: {message.splitlines()[0] if message else ''}")
        QMessageBox.critical(self, title, message)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.test_worker is not None and self.test_worker.isRunning():
            self.test_worker.wait(2000)
        super().closeEvent(event)


def use_light_theme(app: QApplication) -> None:
    """Draw the GUI light whatever the system appearance (e.g. macOS dark mode).

    The window's style sheets give its panels fixed light backgrounds; under a dark
    system theme Qt would otherwise draw white text and black inputs on them.
    """
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # Qt >= 6.8: native widgets follow it
        hints.setColorScheme(Qt.ColorScheme.Light)
        return
    # Qt < 6.8: native styles ignore an app-set palette, and Fusion's standard
    # palette follows the system's dark mode, so spell out a light one.
    app.setStyle("Fusion")
    role, group = QPalette.ColorRole, QPalette.ColorGroup
    palette = QPalette()
    for r, color in (
        (role.Window, "#efefef"),
        (role.WindowText, "black"),
        (role.Base, "white"),
        (role.AlternateBase, "#f7f7f7"),
        (role.Text, "black"),
        (role.Button, "#efefef"),
        (role.ButtonText, "black"),
        (role.BrightText, "white"),
        (role.Light, "white"),
        (role.Midlight, "#e3e3e3"),
        (role.Mid, "#b8b8b8"),
        (role.Dark, "#9f9f9f"),
        (role.Shadow, "#767676"),
        (role.Highlight, "#308cc6"),
        (role.HighlightedText, "white"),
        (role.ToolTipBase, "#ffffdc"),
        (role.ToolTipText, "black"),
        (role.PlaceholderText, "#8a8a8a"),
        (role.Link, "#0000ff"),
    ):
        palette.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(group.Disabled, r, QColor("#8a8a8a"))
    app.setPalette(palette)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Launch the GUI; an optional argument opens a template (.xml) or run_spec.json."""
    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    use_light_theme(app)
    window = ArcadeSetupWindow()
    window.show()
    if args:
        path = Path(args[0])
        if path.suffix.lower() == ".json":
            window.load_run_spec(path)
        else:
            window.load_template(path)
    return app.exec()
