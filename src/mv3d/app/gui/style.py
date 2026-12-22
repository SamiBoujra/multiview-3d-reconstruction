"""Visual style: one Qt stylesheet and the matching Matplotlib settings."""

from __future__ import annotations

ACCENT = "#00897b"
CACHED = "#1e88e5"
LIVE = "#2e7d32"
SIDEBAR = "#18202b"
BG = "#f3f5f8"
TEXT = "#1f2933"
MUTED = "#5f6b7a"
ERROR_CMAP = "magma"
DISP_CMAP = "turbo"

QSS = f"""
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-family: 'Segoe UI', 'Inter', sans-serif;
                         font-size: 10pt; }}
#sidebar {{ background: {SIDEBAR}; border: none; color: #cfd8e3; font-size: 10.5pt; outline: 0; }}
#sidebar::item {{ padding: 9px 14px; border-left: 3px solid transparent; }}
#sidebar::item:selected {{ background: #243142; color: white; border-left: 3px solid {ACCENT}; }}
#sidebar::item:hover {{ background: #202b39; }}
#brand {{ background: {SIDEBAR}; color: white; font-size: 12pt; font-weight: 600; padding: 14px 14px 4px 14px; }}
#brand_sub {{ background: {SIDEBAR}; color: #8fa0b5; font-size: 8.5pt; padding: 0 14px 12px 14px; }}
#mode_demo {{ background: {CACHED}; color: white; border-radius: 3px; padding: 2px 8px; font-weight: 600; }}
#mode_live {{ background: {LIVE}; color: white; border-radius: 3px; padding: 2px 8px; font-weight: 600; }}
#h1 {{ font-size: 15pt; font-weight: 600; color: #111827; }}
#h2 {{ font-size: 11pt; font-weight: 600; color: #111827; margin-top: 6px; }}
#sub, #source {{ color: {MUTED}; font-size: 9pt; }}
#card {{ background: white; border: 1px solid #dde3ea; border-radius: 6px; }}
#kpi_value {{ font-size: 17pt; font-weight: 600; color: #0f172a; background: transparent; }}
#kpi_label {{ font-size: 8.5pt; color: {MUTED}; background: transparent; }}
#badge_cached {{ background: {CACHED}; color: white; border-radius: 3px; padding: 0 6px; font-size: 8pt; font-weight: 600; }}
#badge_live {{ background: {LIVE}; color: white; border-radius: 3px; padding: 0 6px; font-size: 8pt; font-weight: 600; }}
QPushButton {{ background: white; border: 1px solid #c9d1db; border-radius: 4px; padding: 5px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #a0a8b3; background: #eef1f4; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; font-weight: 600; }}
QPushButton#primary:disabled {{ background: #9fc9c4; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: white; border: 1px solid #c9d1db; border-radius: 4px; padding: 3px 6px; }}
QTableWidget {{ background: white; alternate-background-color: #f7f9fb; gridline-color: #e3e8ee;
                border: 1px solid #dde3ea; selection-background-color: #d7ece9; selection-color: {TEXT}; }}
QHeaderView::section {{ background: #eef2f6; border: none; border-right: 1px solid #dde3ea; padding: 4px 6px;
                        font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid #dde3ea; background: white; }}
QTabBar::tab {{ background: #e7ebf0; padding: 6px 14px; border: 1px solid #dde3ea; border-bottom: none; }}
QTabBar::tab:selected {{ background: white; font-weight: 600; }}
QGroupBox {{ border: 1px solid #dde3ea; border-radius: 6px; margin-top: 12px; background: white; padding: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {MUTED}; font-weight: 600; }}
QProgressBar {{ background: #e3e8ee; border: none; border-radius: 4px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QStatusBar {{ background: #e9edf2; color: {MUTED}; }}
QScrollArea {{ border: none; }}
#hline {{ color: #dde3ea; }}
"""


def apply_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#9aa5b1",
        "axes.grid": True, "grid.color": "#e6eaef", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.fontsize": 8, "image.interpolation": "nearest",
    })
