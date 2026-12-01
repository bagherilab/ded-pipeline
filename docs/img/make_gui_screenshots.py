"""Render the three GUI screens used in the README (docs/img/gui_screen{1,2,3}.png).

    QT_QPA_PLATFORM=offscreen poetry run python docs/img/make_gui_screenshots.py

Loads the sample template into a temporary folder, ticks a few parameters and metrics
(illustrative targets, not the paper's), exports a run directory there, and saves one PNG
per screen. Absolute paths in the window are shown as ~/arcade_demo/... so no local path
ends up in the images. The ARCADE JAR is an empty placeholder file.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox

from inverse_design.gui import app as gui_app
from inverse_design.gui import metrics_plugin
from inverse_design.gui.spec import MetricSpec

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
PERTURB = {
    "CELL_VOLUME_MU",
    "NECROTIC_FRACTION",
    "ACCURACY",
    "AFFINITY",
    "COMPRESSION_TOLERANCE",
    "SYNTHESIS_DURATION_MU",
    "GLUCOSE_UPTAKE_RATE_MU",
    "MIGRATORY_THRESHOLD_MU",
}
BUILTIN_TARGETS = [
    MetricSpec("doub_time", "builtin", 30.0),
    MetricSpec("colony_growth", "builtin", 25.0),
    MetricSpec("symmetry", "builtin", 0.8),
    MetricSpec("act_ratio", "builtin", 0.6),
]


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = Path(tempfile.mkdtemp(prefix="arcade_demo_")).resolve()
    for kind in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, kind, staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    qapp = QApplication.instance() or QApplication([])
    w = gui_app.ArcadeSetupWindow()
    w.resize(1440, 960)
    w.show()
    try:
        shutil.copyfile(SAMPLE, demo / "template.xml")
        assert w.load_template(demo / "template.xml")
        (demo / "arcade.jar").touch()
        w.jar_edit.setText(str(demo / "arcade.jar"))
        for row in range(w.param_table.rowCount()):
            if w.param_table.item(row, 1).text() in PERTURB:
                w.param_table.item(row, 0).setCheckState(Qt.CheckState.Checked)

        custom = demo / "custom_metrics.py"
        metrics_plugin.write_custom_metrics_template(custom)
        assert w.load_custom_file(custom)
        w.builtin_table.apply(BUILTIN_TARGETS)
        w.custom_table.apply([MetricSpec("final_diameter_mm", "custom", 1.5)])
        w._refresh_metric_count()

        w.run_dir_edit.setText(str(demo / "run"))
        assert w.export_run_dir() is not None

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
