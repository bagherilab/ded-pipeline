"""Render the three GUI screens used in the README (docs/img/gui_screen{1,2,3}.png).

    QT_QPA_PLATFORM=offscreen poetry run python docs/img/make_gui_screenshots.py

Fills the GUI with the README's worked example (three parameters, three targets; the
targets are the medians of simulations at the template's own parameter values), exports a
run directory into a temporary folder, and saves one PNG per screen. Absolute paths in the
window are shown as ~/arcade_demo/... so no local path ends up in the images. The ARCADE
JAR is an empty placeholder file.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox

from inverse_design.gui import app as gui_app
from inverse_design.gui.spec import MetricSpec, ParameterSpec

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
RANGES = {  # prior ranges; the template's values (637, 2250, 10) are the truth to recover
    "SYNTHESIS_DURATION_MU": (400.0, 900.0),
    "CELL_VOLUME_MU": (1500.0, 3000.0),
    "MIGRATORY_THRESHOLD_MU": (2.0, 20.0),
}
TARGETS = [
    MetricSpec("doub_time", "builtin", 43.2),
    MetricSpec("colony_growth", "builtin", 28.4),
    MetricSpec("symmetry", "builtin", 0.9),
]
# Illustrative Slurm account and login name (Hyak layout /gscratch/<group>/<user>/ded_env).
ENV_SETUP = (
    "module load openjdk/23.0.1\ncommand -v conda >/dev/null || module load conda\n"
    "conda activate /gscratch/mylab/netid/ded_env"
)


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = Path(tempfile.mkdtemp(prefix="arcade_demo_")).resolve()
    for kind in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, kind, staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    qapp = QApplication.instance() or QApplication([])
    gui_app.use_light_theme(qapp)
    w = gui_app.ArcadeSetupWindow()
    w.resize(*w.DEFAULT_WINDOW_SIZE)
    w.show()
    try:
        shutil.copyfile(SAMPLE, demo / "template.xml")
        assert w.load_template(demo / "template.xml")
        (demo / "arcade.jar").touch()
        w.jar_edit.setText(str(demo / "arcade.jar"))
        detected = {d.label: d for d in w.detected}
        params = [
            ParameterSpec(detected[label].ref.key, label, detected[label].xml_value, lo, hi)
            for label, (lo, hi) in RANGES.items()
        ]
        assert not w.apply_parameters(params)
        w.seeds_spin.setValue(3)
        w.builtin_table.apply(TARGETS)
        w._refresh_metric_count()

        w.particles_spin.setValue(128)
        w.generations_spin.setValue(5)
        w.cpu_spin.setValue(32)
        w.run_dir_edit.setText(str(demo / "my_calibration"))
        w.account_edit.setText("mylab")
        w.cluster_user_edit.setText("netid")
        w.partition_edit.setText("compute")
        w.total_cpus_spin.setValue(128)
        w.env_edit.setPlainText(ENV_SETUP)
        assert w.export_run_dir() is not None
        w.filter_edit.setText("_MU")
        w._sort_params(0)  # the three perturbed parameters first

        originals: dict = {}

        def restore() -> None:
            for widget, text in originals.items():
                widget.blockSignals(True)
                widget.setText(text)
                widget.blockSignals(False)
            originals.clear()

        def scrub() -> None:
            home = str(Path.home())
            for cls in (QLineEdit, QLabel):
                for widget in w.findChildren(cls):
                    text = widget.text()
                    if str(demo) in text or home in text:
                        originals[widget] = text
                        widget.blockSignals(True)  # display only: no re-validation
                        widget.setText(text.replace(str(demo), "~/arcade_demo").replace(home, "~"))
                        widget.blockSignals(False)
                        if isinstance(widget, QLineEdit):
                            widget.setCursorPosition(0)
            w.statusBar().clearMessage()

        for index in range(3):
            restore()
            w.go_to(index)
            w.param_table.scrollToTop()
            qapp.processEvents()
            scrub()
            qapp.processEvents()
            path = out_dir / f"gui_screen{index + 1}.png"
            w.grab().save(str(path))
            print("saved", path)
    finally:
        w.close()
        shutil.rmtree(demo, ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
