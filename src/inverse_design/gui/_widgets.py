"""Small reusable widgets for the setup GUI."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class NoFocusDelegate(QStyledItemDelegate):
    """Draw cells without the focus frame: the tables have no selection, so the frame
    only looked like a stray highlighted box."""

    def paint(self, painter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)


class CenteredCheckDelegate(NoFocusDelegate):
    """A tick box centred in its cell (Qt draws it at the left edge)."""

    def paint(self, painter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        checked = opt.checkState == Qt.CheckState.Checked
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        opt.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        opt.text = ""
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        size = style.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth, None, widget)
        box = QStyleOptionViewItem(opt)
        box.rect = QRect(0, 0, size, size)
        box.rect.moveCenter(option.rect.center())
        box.state &= ~(QStyle.StateFlag.State_On | QStyle.StateFlag.State_Off)
        box.state |= QStyle.StateFlag.State_On if checked else QStyle.StateFlag.State_Off
        style.drawPrimitive(
            QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck, box, painter, widget
        )


class CollapsibleSection(QFrame):
    """A titled box whose body folds away; folded, its header shows a one-line summary.

    Optional settings live in folded sections, so a screen shows only what must be
    filled in; the summary says what the folded fields hold (e.g. the defaults).
    """

    def __init__(
        self, title: str, *, tag: str = "optional", expanded: bool = False, parent=None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("section")
        self.setStyleSheet(
            "#section { background: #f4f4f4; border: 1px solid #858585; }"
            "#sectionHeader { border: none; font-weight: bold; text-align: left;"
            " padding: 4px 2px; background: transparent; }"
            "#sectionHeader:hover { color: #1f5fa8; }"
        )
        self._title = title
        self._label = f"{title} ({tag})" if tag else title
        self.header = QToolButton()
        self.header.setObjectName("sectionHeader")
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setCheckable(True)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.toggled.connect(self.set_expanded)
        self.summary = QLabel()
        self.summary.setStyleSheet("color: #555;")
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        head = QHBoxLayout()
        head.setContentsMargins(4, 0, 4, 0)
        self.header.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        head.addWidget(self.header)
        head.addWidget(self.summary, 1)
        head.addStretch(0)
        self.body = QWidget()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 2, 4, 4)
        outer.setSpacing(2)
        outer.addLayout(head)
        outer.addWidget(self.body)
        self._has_problem = False
        self.set_expanded(expanded)

    def title(self) -> str:
        return self._title

    def is_expanded(self) -> bool:
        return self.header.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        if self.header.isChecked() != expanded:
            self.header.setChecked(expanded)  # re-enters through toggled
            return
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.header.setText(self._label)
        self.body.setVisible(expanded)
        self.summary.setVisible(not expanded)

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)
        self.summary.setToolTip(text)

    def set_problem(self, has_problem: bool) -> None:
        """Mark the section red, and unfold it, while one of its fields is invalid."""
        if has_problem and not self._has_problem:
            self.set_expanded(True)
        self._has_problem = has_problem
        self.header.setStyleSheet("color: #b00020;" if has_problem else "")
