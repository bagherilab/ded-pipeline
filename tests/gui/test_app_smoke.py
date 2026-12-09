"""Offscreen smoke test of the PySide6 setup GUI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from inverse_design.gui import app as gui_app  # noqa: E402
from inverse_design.gui import export, metrics_plugin, xml_template  # noqa: E402
from inverse_design.gui.spec import (  # noqa: E402
    DetectedParam,
    MetricSpec,
    ParamRef,
    SimulationSettings,
)

SAMPLE = (
    Path(__file__).resolve().parents[2] / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialogs(monkeypatch):
    """Record modal dialogs instead of blocking the test."""
    shown: list[tuple[str, str]] = []

    def record(kind):
        def _show(_parent, title, text, *args, **kwargs):
            shown.append((kind, f"{title}: {text}"))
            return QMessageBox.StandardButton.Yes

        return _show

    for kind in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, record(kind))
    return shown


@pytest.fixture
def fake_backend(monkeypatch):
    """Deterministic template/metric functions so the test does not depend on other blocks."""
    detected = [
        DetectedParam(
            ParamRef("population", "cancerous", "CELL_VOLUME", field="MU"),
            2250.0,
            "CELL_VOLUME_MU",
            "NORMAL(MU=2250,SIGMA=200)",
        ),
        DetectedParam(ParamRef("population", "cancerous", "ACCURACY"), 0.8, "ACCURACY", "0.8"),
        DetectedParam(
            ParamRef("layer", "GLUCOSE", "CONCENTRATION", "generator"),
            0.005,
            "GLUCOSE_CONCENTRATION",
            "0.005",
        ),
    ]
    sim = SimulationSettings(seeds=10, ticks=10080, interval=720, radius=10, margin=2)
    monkeypatch.setattr(xml_template, "detect_parameters", lambda _p: list(detected))
    monkeypatch.setattr(xml_template, "read_simulation_settings", lambda _p: sim)
    monkeypatch.setattr(
        xml_template, "default_range", lambda v, _r: (0.0, 1.0) if v == 0 else (0.5 * v, 1.5 * v)
    )
    monkeypatch.setattr(
        xml_template,
        "write_template_copy",
        lambda src, out, s: Path(out).write_text(Path(src).read_text()),
    )
    monkeypatch.setattr(
        metrics_plugin,
        "builtin_metrics",
        lambda: [
            metrics_plugin.MetricInfo("n_cells", "Number of cells", "cells"),
            metrics_plugin.MetricInfo("doub_time", "Doubling time", "hr"),
        ],
    )
    return detected


def test_light_theme_under_dark_system(qapp, monkeypatch):
    """macOS dark mode must not draw white text on the GUI's light panels."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPalette

    class Hints:  # Qt >= 6.8 (the offscreen platform ignores a real request)
        requested = None

        def setColorScheme(self, scheme):  # noqa: N802 - Qt API
            self.requested = scheme

    hints = Hints()
    with monkeypatch.context() as m:
        m.setattr(qapp, "styleHints", lambda: hints)
        gui_app.use_light_theme(qapp)
    assert hints.requested == Qt.ColorScheme.Light

    style, palette = qapp.style().name(), qapp.palette()
    try:
        monkeypatch.setattr(qapp, "styleHints", lambda: object())  # Qt < 6.8
        gui_app.use_light_theme(qapp)
        assert qapp.style().name().lower() == "fusion"
        for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text):
            assert qapp.palette().color(role).lightness() < 64
        for role in (QPalette.ColorRole.Window, QPalette.ColorRole.Base):
            assert qapp.palette().color(role).lightness() > 200
    finally:
        qapp.setStyle(style)
        qapp.setPalette(palette)


def test_pages_switch(qapp, dialogs):
    window = gui_app.ArcadeSetupWindow()
    window.show()
    assert "ARCADE" in gui_app.STAGE_NAMES[0] and "DED" in gui_app.STAGE_NAMES[2]
    sections = {s.title(): s for s in window.findChildren(gui_app.CollapsibleSection)}
    assert {"DED settings", "ARCADE simulation settings", "Resources"} <= set(sections)
    assert not any(s.is_expanded() for s in sections.values())  # optional: folded
    for index in (1, 2, 1, 0):
        window.go_to(index)
        qapp.processEvents()
        assert window.stage_pages.currentIndex() == index
        assert gui_app.STAGE_NAMES[index] in window.stage_indicator.text()
    assert window.validation_list.count() > 0  # problems listed with nothing loaded
    window.close()


def test_configure_and_export(qapp, dialogs, fake_backend, tmp_path, monkeypatch):
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE)
    assert window.param_table.rowCount() == 3
    assert window.param_box.title().startswith("Detected parameters (3)")
    assert window.duration_ticks.text() == "= 10080 ticks"

    window.filter_edit.setText("glucose")
    assert [window.param_table.isRowHidden(r) for r in range(3)] == [True, True, False]
    window.filter_edit.setText("")
    window._set_visible_checks(True)
    window.param_table.item(2, window.MIN_COL).setText("0.001")

    jar = tmp_path / "arcade.jar"
    jar.write_text("")
    window.jar_edit.setText(str(jar))
    window.builtin_table.apply(
        [MetricSpec("n_cells", "builtin", 120.0), MetricSpec("doub_time_std", "builtin", 2.0)]
    )
    window.run_dir_edit.setText(str(tmp_path / "run"))
    window.account_edit.setText("cheme")
    window.env_edit.setPlainText("module load coenv/jdk/17.0.8")
    window.java_xmx_edit.setText("2048m")
    window.go_to(2)
    qapp.processEvents()

    spec, problems, _ = window.collect_spec()
    assert problems == []
    assert spec.cluster.account == "cheme" and spec.cluster.partition == ""
    assert spec.java_xmx == "2048m"
    window.java_xmx_edit.setText("4g")  # not below the 4G memory per CPU: blocks export
    _, problems, warnings = window.collect_spec()
    assert any("-Xmx4g" in p for p in problems)
    assert not any("-Xmx4g" in w for w in warnings)
    window.java_xmx_edit.setText("2048m")
    assert [m.name for m in spec.metrics] == ["n_cells", "doub_time_std"]
    assert spec.parameters[2].min == pytest.approx(0.001)

    assert not window.dry_run_button.isEnabled()
    spec_path = window.export_run_dir()
    assert spec_path is not None and spec_path.is_file(), dialogs
    assert (spec_path.parent / "arcade.jar").is_file()  # copied by default
    assert "#SBATCH --account=cheme" in (spec_path.parent / "slurm_run.sh").read_text()
    assert "module load coenv/jdk/17.0.8" in (spec_path.parent / "env.sh").read_text()
    assert '"java_xmx": "2048m"' in spec_path.read_text()
    assert export.run_command(spec_path.parent) == window.command_edit.text()
    assert window.dry_run_button.isEnabled()
    reports: list = []
    monkeypatch.setattr(gui_app.TextReportDialog, "exec", lambda self: reports.append(self))
    ok = window.dry_run()
    assert isinstance(ok, bool) and len(reports) == 1
    assert window.last_dry_run[0] is ok
    assert "ARCADE calibration plan" in window.last_dry_run[1]
    assert "java heap     -Xmx2048m" in window.last_dry_run[1]

    other = gui_app.ArcadeSetupWindow()
    assert other.load_run_spec(spec_path)
    assert len(other.selected_parameters()[0]) == 3
    assert other.collect_spec()[1] == []
    assert other.java_xmx_edit.text() == "2048m"
    assert other.builtin_table.state()["doub_time_std"] == (True, "2")
    assert other.jar_edit.text() == str(spec_path.parent / "arcade.jar")
    assert other.copy_jar_check.isChecked() and other.account_edit.text() == "cheme"
    assert other.export_run_dir() == spec_path  # re-export in place keeps the JAR copy

    window.account_edit.setText("two words")
    assert any("one word" in p for p in window.collect_spec()[1])
    window.account_edit.setText("")
    assert any("Slurm account" in p for p in window.collect_spec()[1])
    window.account_edit.setText("cheme")
    window.jar_edit.setText(str(tmp_path / "missing.jar"))
    assert any("cannot be copied" in p for p in window.collect_spec()[1])
    window.copy_jar_check.setChecked(False)
    _, problems, warnings = window.collect_spec()
    assert problems == [] and any("does not exist" in w for w in warnings)
    window.close()
    other.close()


def test_bad_template_reports_error(qapp, dialogs, tmp_path, monkeypatch):
    bad = tmp_path / "bad.xml"
    bad.write_text("<set><series/><series/></set>")

    def raise_error(_path):
        raise xml_template.TemplateError("needs exactly one <series>")

    monkeypatch.setattr(xml_template, "detect_parameters", raise_error)
    window = gui_app.ArcadeSetupWindow()
    assert not window.load_template(bad)
    assert any("exactly one" in text for _, text in dialogs)
    assert window.template_path is None
    window.close()


def test_real_sample_template(qapp, dialogs):
    try:
        xml_template.detect_parameters(SAMPLE)
    except NotImplementedError:
        pytest.skip("xml_template is still a stub")
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE), dialogs
    assert window.param_table.rowCount() > 10
    assert window.simulation_settings().ticks == 10080
    window.close()


def test_custom_metric_test_runs_in_thread(qapp, dialogs, monkeypatch, tmp_path):
    custom = tmp_path / "custom_metrics.py"
    custom.write_text("def final_diameter_mm(seed):\n    return 1.0\n")
    result = metrics_plugin.MetricTestResult(
        "final_diameter_mm", [1.0, float("nan")], ["seed 1: boom"], 1.0, 0.0
    )
    monkeypatch.setattr(
        metrics_plugin,
        "load_custom_metrics",
        lambda _p, _code=(): {"final_diameter_mm": lambda s: 1.0},
    )
    monkeypatch.setattr(metrics_plugin, "test_custom_metrics", lambda _f, _c, _code=(): [result])
    shown: list = []
    monkeypatch.setattr(gui_app.MetricTestDialog, "exec", lambda self: shown.append(self))

    window = gui_app.ArcadeSetupWindow()
    assert window.load_custom_file(custom)
    assert window.custom_table.names == ["final_diameter_mm"]
    window.start_metric_test(tmp_path)
    window.test_worker.wait(5000)
    for _ in range(20):
        qapp.processEvents()
        if shown:
            break
    assert shown and "1 seed error" in window.test_status.text()
    window.close()


def test_parameters_are_listed_alphabetically(qapp, dialogs):
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE), dialogs
    labels = [d.label for d in window.detected]
    assert labels == sorted(labels, key=lambda label: (label.lower(), label))
    shown = [window.param_table.item(row, 1).text() for row in range(len(labels))]
    assert shown == labels
    window.close()


def test_file_dialogs_start_at_the_repository_root(qapp, dialogs, monkeypatch, tmp_path):
    root = Path(gui_app.__file__).resolve().parents[3]
    assert gui_app._repo_root() == root
    starts: list = []
    sidebars: list = []
    picked = tmp_path / "picked"
    picked.mkdir()
    (picked / "x.jar").write_text("")
    answers = [str(picked / "x.jar"), None, None, None]

    def fake_exec(dialog):
        starts.append(dialog.directory().absolutePath())
        sidebars.append([url.toLocalFile() for url in dialog.sidebarUrls()])
        answer = answers.pop(0)
        if answer is None:
            return gui_app.QDialog.DialogCode.Rejected
        monkeypatch.setattr(dialog, "selectedFiles", lambda: [answer])
        return gui_app.QDialog.DialogCode.Accepted

    monkeypatch.setattr(gui_app.QFileDialog, "exec", fake_exec)
    window = gui_app.ArcadeSetupWindow()
    window.choose_jar()  # a file in another folder: the next dialogs still open at root
    assert window.jar_edit.text() == str(picked / "x.jar")
    window.choose_run_dir()
    window.add_code_folder()
    window.choose_jar()
    assert starts == [str(root)] * 4
    # ... but the folder just used is one click away, beside the repository and home.
    assert sidebars[0][:2] == [str(root), str(Path.home())]
    assert str(picked) in sidebars[1]
    window.close()


def test_wsl_dialogs_have_a_path_field_instead_of_the_look_in_popup(qapp, tmp_path):
    (tmp_path / "sub").mkdir()
    dialog = gui_app.QFileDialog(None, "pick", str(tmp_path))
    dialog.setOption(gui_app.QFileDialog.Option.DontUseNativeDialog, True)
    gui_app._use_path_bar(dialog)
    dialog.show()
    bar = dialog.findChild(gui_app.QLineEdit, "lookInPath")
    assert bar is not None and bar.isVisible()
    assert not dialog.findChild(gui_app.QComboBox, "lookInCombo").isVisible()
    assert bar.text() == str(tmp_path)
    bar.setText(str(tmp_path / "sub"))
    bar.returnPressed.emit()
    assert dialog.directory().absolutePath() == str(tmp_path / "sub")
    bar.setText(str(tmp_path / "missing"))
    bar.returnPressed.emit()  # not a folder: back to the current one
    assert bar.text() == str(tmp_path / "sub")
    dialog.close()


def test_run_dir_browse_suggests_a_new_folder(qapp, dialogs, fake_backend, tmp_path):
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert window.suggest_run_dir(empty) == empty  # an empty folder is used as is
    (tmp_path / "old_run").mkdir()
    (tmp_path / "old_run" / "run_spec.json").write_text("{}")
    assert window.suggest_run_dir(tmp_path / "old_run") == tmp_path / "old_run"  # re-export
    first = window.suggest_run_dir(tmp_path)  # a busy folder: a new run folder in it
    assert first.parent == tmp_path and first.name.startswith(SAMPLE.stem + "_")
    first.mkdir()
    assert window.suggest_run_dir(tmp_path).name == first.name + "_2"
    window.close()


def test_only_ticked_rows_can_be_edited(qapp, dialogs, fake_backend):
    from PySide6.QtCore import Qt

    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE)
    table = window.param_table
    min_item = table.item(0, window.MIN_COL)
    assert not min_item.flags() & Qt.ItemFlag.ItemIsEditable  # unticked: locked
    window._on_param_cell_clicked(0, 1)  # a click outside the tick column does nothing
    assert not window._is_checked(0)
    window._on_param_cell_clicked(0, 0)  # anywhere in the tick cell toggles it
    assert window._is_checked(0) and min_item.flags() & Qt.ItemFlag.ItemIsEditable
    window._on_param_cell_clicked(0, 0)
    assert not window._is_checked(0) and not min_item.flags() & Qt.ItemFlag.ItemIsEditable

    metrics = window.builtin_table
    row = metrics.names.index("n_cells")
    assert not metrics.item(row, 3).flags() & Qt.ItemFlag.ItemIsEditable
    metrics._on_cell_clicked(row, 2)
    assert metrics.item(row, 3).flags() & Qt.ItemFlag.ItemIsEditable
    assert metrics.state()["n_cells"][0] is True
    window.close()


def test_sorting_the_parameter_table_keeps_each_row_its_parameter(qapp, dialogs, fake_backend):
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE)
    table = window.param_table
    labels = [table.item(row, 1).text() for row in range(table.rowCount())]
    assert labels == sorted(labels, key=str.lower)
    first = window.detected[0]
    table.item(0, window.MIN_COL).setText("0.25")
    window._on_param_cell_clicked(0, 0)

    window._sort_params(2)  # by template value: numbers, not text
    values = [float(table.item(row, 2).text()) for row in range(table.rowCount())]
    assert values == sorted(values)
    window._sort_params(0)  # ticked rows first
    assert window._is_checked(0) and table.item(0, 1).text() == first.label
    params, problems = window.selected_parameters()
    assert problems == [] and [(p.key, p.min) for p in params] == [(first.ref.key, 0.25)]
    window.filter_edit.setText(first.label)
    assert [r for r in range(table.rowCount()) if not table.isRowHidden(r)] == [0]
    window.close()


def test_run_on_this_computer(qapp, dialogs, fake_backend, tmp_path):
    window = gui_app.ArcadeSetupWindow()
    assert window.load_template(SAMPLE)
    window._set_visible_checks(True)
    jar = tmp_path / "arcade.jar"
    jar.write_text("")
    window.jar_edit.setText(str(jar))
    window.builtin_table.apply([MetricSpec("n_cells", "builtin", 120.0)])
    window.run_dir_edit.setText(str(tmp_path / "run"))
    window.java_xmx_edit.setText("4g")  # would not fit Slurm's 4G per CPU
    window.show()
    window.go_to(2)
    assert window.cluster_box.isVisible()
    problems = window.collect_spec()[1]
    assert any("Slurm account" in p for p in problems)
    assert any("-Xmx4g" in p for p in problems)
    window.refresh_validation()
    assert window.resources_section.is_expanded()  # the heap problem unfolds its section

    window.set_runs_on_slurm(False)
    assert not window.cluster_box.isVisible() and not window.mem_edit.isVisible()
    assert window.java_xmx_edit.isVisible()  # the heap still applies on this computer
    spec, problems, warnings = window.collect_spec()
    assert problems == [] and spec.cluster.use_slurm is False
    assert not any("Environment setup" in w for w in warnings)
    spec_path = window.export_run_dir()
    assert spec_path is not None

    other = gui_app.ArcadeSetupWindow()
    assert other.load_run_spec(spec_path)
    assert not other.runs_on_slurm()
    window.close()
    other.close()


def test_env_setup_is_prefilled_and_follows_account(qapp, dialogs):
    window = gui_app.ArcadeSetupWindow()
    text = window.env_edit.toPlainText()
    assert text == (
        "module load openjdk/23.0.1\ncommand -v conda >/dev/null || module load conda\n"
        "conda activate /gscratch/<group>/<user>/ded_env"
    )
    assert gui_app.env_setup_warnings(text)  # placeholders until both fields are set
    window.account_edit.setText("otherlab")
    assert window.env_edit.toPlainText().endswith("/gscratch/otherlab/<user>/ded_env")
    window.cluster_user_edit.setText("someone")  # the folder, not necessarily the login name
    text = window.env_edit.toPlainText()
    assert text.endswith("/gscratch/otherlab/someone/ded_env")
    assert gui_app.env_setup_warnings(text) == []

    # cheme shares one environment: the folder does not change it
    window.account_edit.setText("cheme")
    assert window.env_edit.toPlainText().endswith("conda activate /gscratch/cheme/chiu/ded_env")
    window.cluster_user_edit.setText("chiu")
    text = window.env_edit.toPlainText()
    assert text.endswith("conda activate /gscratch/cheme/chiu/ded_env")
    assert gui_app.env_setup_warnings(text) == []
    settings = window.cluster_settings()
    assert settings.env_setup == text and settings.user == "chiu"

    window.env_edit.setPlainText("source /my/venv/bin/activate")  # edited: no longer follows
    window.account_edit.setText("other")
    window.cluster_user_edit.setText("someone")
    assert window.env_edit.toPlainText() == "source /my/venv/bin/activate"
    assert gui_app.env_setup_warnings("")[0].startswith("Environment setup is empty")

    window.set_cluster_settings(settings)  # a loaded run restores both fields
    assert window.cluster_user_edit.text() == "chiu"
    assert window.env_edit.toPlainText() == text
    window.close()
