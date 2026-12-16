"""SuPerPoV Topology Explorer (draft).

An interactive window for looking at representative cycles and vineyards:

* pick a winter and step through its days with the slider;
* the map shows, for the longest H1 bars of that day, the rim cycle (R column of
  the death triangle, the same loop as union-find), the V cycle of the birth edge,
  and the deep core of the basin;
* "Compute vineyard" follows every bar continuously through the winter; the lower
  panel shows the vines, and the map colours each bar by its vine, so the same
  feature has the same colour in both panels. Click the vineyard to jump to a day.

Run:  python topology_explorer.py            (data in or next to the SuPerPoV folder)
      python topology_explorer.py --data PATH
"""
import argparse
import glob
import os
import re
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import pandas as pd

from superpov.compute import DailyAnalyzer
from superpov.cycles import CycleEngine
from superpov.vineyard import compute_vineyard, rank_swaps

VINE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
KIND_STYLE = {"rim": dict(lw=1.8, ls="-"), "V": dict(lw=1.0, ls=(0, (1, 1.5))), "core": dict(lw=1.3, ls=(0, (4, 2)))}


def find_data_files(folder):
    """{pressure: [txt files]} from gph_<N>hpa folders in ``folder`` (or the folder itself)."""
    folder = os.path.normpath(os.path.expanduser(folder.strip().strip('"').strip("'")))
    if re.fullmatch(r"gph_\d+hpa", os.path.basename(folder), re.IGNORECASE):
        folder = os.path.dirname(folder)
    files = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            m = re.fullmatch(r"gph_(\d+)hpa", name, re.IGNORECASE)
            if m and os.path.isdir(os.path.join(folder, name)):
                files.setdefault(int(m.group(1)), []).extend(
                    sorted(glob.glob(os.path.join(folder, name, "*.txt"))))
    return folder, files


def winter_of(path):
    with open(path, encoding="utf-8-sig") as f:
        f.readline()
        first = f.readline().split("\t")[0]
    y, mth = int(first[:4]), int(first[5:7])
    return y if mth >= 11 else y - 1


class Explorer:
    def __init__(self, root, data_folder=None):
        self.root = root
        root.title("SuPerPoV - Topology Explorer (draft)")
        self.analyzer = DailyAnalyzer(cache_dir=None)
        self.analyzer._prepare_geometry()
        self.surface = self.analyzer._templates[0]
        self.engine = CycleEngine(self.surface, self.analyzer.resolution)
        self.triang = mtri.Triangulation(self.engine.x / 1e3, self.engine.y / 1e3, self.engine.tri)
        self.fields = None
        self.dates = []
        self.scores = None
        self.vineyard = None
        self.vine_color = {}
        self.day = 0
        script = os.path.dirname(os.path.abspath(__file__))
        self.data_var = tk.StringVar(value=data_folder or script)
        self._build_controls()
        self._build_figure()
        self.scan_data()

    # ---------------------------------------------------------------- layout
    def _build_controls(self):
        left = tk.Frame(self.root)
        left.grid(row=0, column=0, sticky="ns", padx=8, pady=8)

        f = tk.LabelFrame(left, text="DATA", padx=8, pady=6)
        f.pack(fill="x", pady=4)
        tk.Entry(f, textvariable=self.data_var, width=34).grid(row=0, column=0, columnspan=2, sticky="we")
        tk.Button(f, text="Browse...", command=self.browse).grid(row=0, column=2, padx=4)
        tk.Label(f, text="Pressure (hPa):").grid(row=1, column=0, sticky="w", pady=4)
        self.press_var = tk.StringVar()
        self.press_box = ttk.Combobox(f, textvariable=self.press_var, width=6, state="readonly")
        self.press_box.grid(row=1, column=1, sticky="w")
        self.press_box.bind("<<ComboboxSelected>>", lambda e: self.fill_winters())
        tk.Label(f, text="Winter:").grid(row=2, column=0, sticky="w")
        self.winter_var = tk.StringVar()
        self.winter_box = ttk.Combobox(f, textvariable=self.winter_var, width=10, state="readonly")
        self.winter_box.grid(row=2, column=1, sticky="w")
        tk.Button(f, text="Load winter", command=self.load_winter).grid(row=2, column=2, padx=4)

        f = tk.LabelFrame(left, text="DATE", padx=8, pady=6)
        f.pack(fill="x", pady=4)
        self.date_var = tk.StringVar()
        row = tk.Frame(f); row.pack(fill="x")
        tk.Button(row, text="<", width=2, command=lambda: self.step(-1)).pack(side="left")
        e = tk.Entry(row, textvariable=self.date_var, width=12, justify="center")
        e.pack(side="left", padx=4); e.bind("<Return>", lambda ev: self.goto_date())
        tk.Button(row, text=">", width=2, command=lambda: self.step(1)).pack(side="left")
        self.day_scale = tk.Scale(f, from_=0, to=180, orient="horizontal", showvalue=False,
                                  length=250, command=lambda v: self.set_day(int(float(v))))
        self.day_scale.pack(fill="x", pady=4)

        f = tk.LabelFrame(left, text="REPRESENTATIVE CYCLES", padx=8, pady=6)
        f.pack(fill="x", pady=4)
        self.show = {k: tk.BooleanVar(value=v) for k, v in (("rim", True), ("V", True), ("core", True))}
        tk.Checkbutton(f, text="Rim: R cycle (= union-find loop)   ——", variable=self.show["rim"],
                       command=self.redraw).pack(anchor="w")
        tk.Checkbutton(f, text="Birth: V cycle   ·····", variable=self.show["V"],
                       command=self.redraw).pack(anchor="w")
        row = tk.Frame(f); row.pack(anchor="w")
        tk.Checkbutton(row, text="Core: deepest", variable=self.show["core"], command=self.redraw).pack(side="left")
        self.core_var = tk.IntVar(value=25)
        tk.Spinbox(row, from_=5, to=95, increment=5, width=4, textvariable=self.core_var,
                   command=self.redraw).pack(side="left")
        tk.Label(row, text="% of bar   - - -").pack(side="left")
        row = tk.Frame(f); row.pack(anchor="w", pady=2)
        tk.Label(row, text="Bars to show:").pack(side="left")
        self.k_var = tk.IntVar(value=2)
        for k in (1, 2, 3):
            tk.Radiobutton(row, text=str(k), variable=self.k_var, value=k, command=self.redraw).pack(side="left")
        row = tk.Frame(f); row.pack(anchor="w")
        tk.Label(row, text="Tie order:").pack(side="left")
        self.tie_var = tk.StringVar(value="index")
        tk.Radiobutton(row, text="by index", variable=self.tie_var, value="index", command=self.redraw).pack(side="left")
        tk.Radiobutton(row, text="random", variable=self.tie_var, value="random", command=self.redraw).pack(side="left")

        f = tk.LabelFrame(left, text="VINEYARD", padx=8, pady=6)
        f.pack(fill="x", pady=4)
        row = tk.Frame(f); row.pack(anchor="w")
        tk.Label(row, text="Interpolation step (m):").pack(side="left")
        self.step_var = tk.DoubleVar(value=2.0)
        tk.Entry(row, textvariable=self.step_var, width=5).pack(side="left")
        row = tk.Frame(f); row.pack(anchor="w", pady=2)
        tk.Label(row, text="Grey out vines shorter than (m):").pack(side="left")
        self.minvine_var = tk.DoubleVar(value=100.0)
        tk.Entry(row, textvariable=self.minvine_var, width=6).pack(side="left")
        self.vine_btn = tk.Button(f, text="Compute vineyard for this winter", command=self.start_vineyard)
        self.vine_btn.pack(fill="x", pady=3)
        self.progress = ttk.Progressbar(f, length=240, mode="determinate")
        self.progress.pack(fill="x")
        self.swap_var = tk.BooleanVar(value=True)
        tk.Checkbutton(f, text="Mark swaps of the two longest vines", variable=self.swap_var,
                       command=self.draw_vineyard).pack(anchor="w")

        f = tk.LabelFrame(left, text="BARS ON THIS DAY", padx=8, pady=6)
        f.pack(fill="both", expand=True, pady=4)
        cols = ("rank", "vine", "depth", "rim", "V/rim")
        self.table = ttk.Treeview(f, columns=cols, show="headings", height=4)
        for c, w in zip(cols, (40, 45, 70, 70, 55)):
            self.table.heading(c, text=c); self.table.column(c, width=w, anchor="center")
        self.table.pack(fill="both", expand=True)
        tk.Label(f, text="depth in m; rim = enclosed area, million km²", fg="gray30").pack(anchor="w")

        tk.Button(left, text="Save figure...", command=self.save_figure).pack(fill="x", pady=4)
        self.status = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.status, anchor="w", fg="gray25").grid(
            row=1, column=0, columnspan=2, sticky="we", padx=8)

    def _build_figure(self):
        self.fig = plt.Figure(figsize=(9.6, 8.4), dpi=100)
        gs = self.fig.add_gridspec(3, 1, height_ratios=[3.4, 0.6, 1.5], hspace=0.28,
                                   left=0.08, right=0.98, top=0.96, bottom=0.06)
        self.ax_map = self.fig.add_subplot(gs[0])
        self.ax_score = self.fig.add_subplot(gs[1])
        self.ax_vine = self.fig.add_subplot(gs[2], sharex=self.ax_score)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self.root.columnconfigure(1, weight=1); self.root.rowconfigure(0, weight=1)
        self.canvas.mpl_connect("button_press_event", self.on_click)

    # ----------------------------------------------------------------- data
    def browse(self):
        d = filedialog.askdirectory()
        if d:
            self.data_var.set(d); self.scan_data()

    def scan_data(self):
        self.files = {}
        for folder in (self.data_var.get(), os.path.dirname(self.data_var.get())):
            _, files = find_data_files(folder)
            if files:
                self.files = files; break
        self.press_box["values"] = sorted(self.files)
        if self.files:
            self.press_var.set(10 if 10 in self.files else sorted(self.files)[0])
            self.fill_winters()
        else:
            self.status.set("No gph_<N>hpa folders found in or next to " + self.data_var.get())

    def fill_winters(self):
        p = int(self.press_var.get())
        self.winter_files = {winter_of(f): f for f in self.files.get(p, [])}
        self.winter_box["values"] = [f"{y}-{(y + 1) % 100:02d}" for y in sorted(self.winter_files)]
        if self.winter_box["values"]:
            self.winter_var.set(self.winter_box["values"][0])

    def load_winter(self):
        y = int(self.winter_var.get()[:4])
        path = self.winter_files[y]
        self.status.set(f"Loading winter {self.winter_var.get()} ...")
        self.root.update_idletasks()
        self.dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(f"{y}-11-01", f"{y + 1}-04-30")]
        self.fields = np.array([self.analyzer.get_values(d, [path]) for d in self.dates])
        rows = []
        for d in self.dates:
            _, sc = self.analyzer.analyze(d, [path])
            rows.append((sc["split"] or 0.0, sc["disp"] or 0.0))
        self.scores = np.array(rows)
        self.vineyard = None; self.vine_color = {}
        self.day_scale.configure(to=len(self.dates) - 1)
        self.status.set(f"Winter {self.winter_var.get()}: {len(self.dates)} days loaded.")
        self.draw_vineyard()
        self.set_day(self.day if self.day < len(self.dates) else 0)

    # ----------------------------------------------------------------- dates
    def set_day(self, day):
        if self.fields is None:
            return
        self.day = max(0, min(day, len(self.dates) - 1))
        self.date_var.set(self.dates[self.day])
        if int(float(self.day_scale.get())) != self.day:
            self.day_scale.set(self.day)
        self.redraw()

    def step(self, delta):
        self.set_day(self.day + delta)

    def goto_date(self):
        if self.date_var.get() in self.dates:
            self.set_day(self.dates.index(self.date_var.get()))
        else:
            messagebox.showinfo("Date", "That date is not in the loaded winter.")

    def on_click(self, event):
        if event.inaxes in (self.ax_vine, self.ax_score) and event.xdata is not None and self.fields is not None:
            self.set_day(int(round(event.xdata)))

    # --------------------------------------------------------------- vineyard
    def start_vineyard(self):
        if self.fields is None:
            return
        self.vine_btn.configure(state="disabled")
        self.progress["value"] = 0
        step = float(self.step_var.get())

        def work():
            def prog(done, total):
                self.root.after(0, lambda: self.progress.configure(value=100 * done / total))
            vy = compute_vineyard(self.surface, self.fields, step_m=step, progress=prog)
            self.root.after(0, lambda: self.vineyard_done(vy))
        threading.Thread(target=work, daemon=True).start()
        self.status.set("Computing vineyard ...")

    def vineyard_done(self, vy):
        self.vineyard = vy
        life = vy.lifetimes()
        longest = sorted(life, key=lambda v: -life[v][2])
        self.vine_color = {v: VINE_COLORS[i] for i, v in enumerate(longest[:len(VINE_COLORS)])
                           if life[v][2] >= float(self.minvine_var.get())}
        self.vine_btn.configure(state="normal")
        self.status.set(f"Vineyard: {len(life)} vines longer than 1 m, {len(vy.violations)} stability-bound violations, "
                        f"{vy.ambiguous} ambiguous continuations (mostly tiny bars).")
        self.draw_vineyard(); self.redraw()

    def vine_of(self, bar):
        if self.vineyard is None:
            return None
        snap = self.vineyard.daily(self.day)
        hit = np.flatnonzero(np.isclose(snap["high"], bar["high"]) & np.isclose(snap["low"], bar["low"]))
        return int(snap["vine"][hit[0]]) if len(hit) else None

    # ----------------------------------------------------------------- drawing
    def redraw(self):
        if self.fields is None:
            return
        vals = self.fields[self.day]
        ax = self.ax_map; ax.clear()
        lim = 2 * 6371 * np.sin(np.radians(45)) / 1e3
        cf = ax.tricontourf(self.triang, vals / 1e3, levels=16, cmap="Greys_r", alpha=0.55)
        circ = Circle((0, 0), lim, fill=False, lw=0.6, color="#6B6B6B"); ax.add_patch(circ)
        for a in (cf.collections if hasattr(cf, "collections") else [cf]):
            a.set_clip_path(circ)
        try:
            bars = self.engine.representatives(vals, k=int(self.k_var.get()), tie=self.tie_var.get(),
                                               core_fraction=int(self.core_var.get()) / 100)
        except Exception as err:  # keep the window alive while experimenting
            self.status.set(f"Could not compute cycles: {err}"); bars = []
        self.table.delete(*self.table.get_children())
        for rank, bar in enumerate(bars, 1):
            vine = self.vine_of(bar)
            color = self.vine_color.get(vine, "#444444") if vine is not None else VINE_COLORS[rank - 1]
            for kind in ("core", "V", "rim"):
                if not self.show[kind].get():
                    continue
                e = bar[kind]
                seg = np.stack([np.c_[self.engine.x[e[:, 0]], self.engine.y[e[:, 0]]],
                                np.c_[self.engine.x[e[:, 1]], self.engine.y[e[:, 1]]]], 1) / 1e3
                lc = LineCollection(seg, colors=color, **KIND_STYLE[kind]); lc.set_clip_path(circ)
                ax.add_collection(lc)
            m = bar["minimum_vertex"]
            ax.plot(self.engine.x[m] / 1e3, self.engine.y[m] / 1e3, marker="x", color=color, ms=7, mew=2)
            ax.annotate(str(rank), (self.engine.x[m] / 1e3, self.engine.y[m] / 1e3), xytext=(5, 5),
                        textcoords="offset points", color=color, fontsize=10, fontweight="bold")
            rim_area = self._area(self.engine.region_of_cycle(bar["R_edges"]))
            v_area = self._area(self.engine.region_of_cycle(bar["V_edges"]))
            self.table.insert("", "end", values=(rank, "-" if vine is None else vine,
                                                 f"{bar['persistence']:.0f}", f"{rim_area:.1f}",
                                                 f"{v_area / rim_area:.2f}" if rim_area else "-"))
        ax.plot(0, 0, "k+", ms=8)
        ax.set_aspect("equal"); ax.set_xlim(-lim * 1.02, lim * 1.02); ax.set_ylim(-lim * 1.02, lim * 1.02)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        split, disp = self.scores[self.day]
        ax.set_title(f"{self.dates[self.day]}   split {split:.2f}   displacement {disp:.2f}   "
                     f"(x = each bar's minimum; colour = its vine)", fontsize=10, loc="left")
        self._date_markers()
        self.canvas.draw_idle()

    def _area(self, tris):
        t = self.engine.tri[tris]
        x, y = self.engine.x[t], self.engine.y[t]
        return 0.5 * np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])).sum() / 1e6

    def _date_markers(self):
        for ax in (self.ax_score, self.ax_vine):
            for ln in getattr(ax, "_day_lines", []):
                ln.remove()
            ax._day_lines = [ax.axvline(self.day, color="k", lw=1.0)]

    def draw_vineyard(self):
        if self.fields is None:
            return
        n = len(self.dates)
        a = self.ax_score; a.clear(); a._day_lines = []
        a.plot(range(n), self.scores[:, 0], color="k", lw=1.2, label="split")
        a.plot(range(n), self.scores[:, 1], color="#6B6B6B", lw=1.0, ls="--", label="displacement")
        a.set_ylim(-0.05, 1.1); a.set_ylabel("Score"); a.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
        a.tick_params(labelbottom=False)
        b = self.ax_vine; b.clear(); b._day_lines = []
        if self.vineyard is None:
            b.text(0.5, 0.5, 'Press "Compute vineyard for this winter"', transform=b.transAxes,
                   ha="center", va="center", color="gray")
        else:
            vy = self.vineyard
            order = np.lexsort((vy.t, vy.vine))
            t, v, p = vy.t[order], vy.vine[order], vy.persistence[order]
            cuts = np.flatnonzero(np.diff(v)) + 1
            for tt, vv, pp in zip(np.split(t, cuts), np.split(v, cuts), np.split(p, cuts)):
                if pp.max() < 10:
                    continue
                c = self.vine_color.get(int(vv[0]))
                b.plot(tt, pp, color=c or "#B8B8B8", lw=1.5 if c else 0.6, zorder=3 if c else 1)
            if self.swap_var.get() and len(self.vine_color) >= 2:
                va, vb = list(self.vine_color)[:2]
                for s in rank_swaps(vy, va, vb):
                    b.axvline(s, color="#6B6B6B", ls=":", lw=0.8)
        b.set_yscale("log"); b.set_ylim(1, 8000); b.set_ylabel("Bar length (m)")
        ticks = [i for i, d in enumerate(self.dates) if d.endswith("-01")]
        b.set_xticks(ticks); b.set_xticklabels([pd.Timestamp(self.dates[i]).strftime("%b") for i in ticks])
        b.set_xlim(0, n - 1)
        b.set_title("Vineyard (click to jump to a day)", fontsize=9, loc="left")
        self._date_markers()
        self.canvas.draw_idle()

    def save_figure(self):
        path = filedialog.asksaveasfilename(defaultextension=".png")
        if path:
            self.fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder holding the gph_<N>hpa folders")
    ap.add_argument("--winter", help="e.g. 2008-09 (loads it at start)")
    ap.add_argument("--date", help="YYYY-MM-DD to show at start")
    ap.add_argument("--vineyard", action="store_true", help="compute the vineyard at start")
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)
    args = ap.parse_args()
    root = tk.Tk()
    app = Explorer(root, args.data)
    if args.winter:
        app.winter_var.set(args.winter); app.load_winter()
        if args.date:
            app.date_var.set(args.date); app.goto_date()
        if args.vineyard:
            app.start_vineyard()
    if args.screenshot:
        import subprocess

        def shoot():
            if args.vineyard and app.vineyard is None:
                root.after(1000, shoot); return
            root.update(); root.after(1500, lambda: (subprocess.run(["import", "-window", "root", args.screenshot]),
                                                     root.destroy()))
        root.after(2000, shoot)
    root.mainloop()


if __name__ == "__main__":
    main()
