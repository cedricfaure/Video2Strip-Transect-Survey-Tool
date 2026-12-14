#!/usr/bin/env python3
"""
transect_gui.py - simple window for transect_strip.py.

Pick a video, choose the line type and a few options, type the dive
information, press "Make strip". Uses only the Python standard library
(tkinter) on top of the packages in requirements.txt.

    python transect_gui.py
"""
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transect_strip as ts  # noqa: E402

SETTINGS = os.path.join(os.path.expanduser("~"), ".transect_strip_gui.json")
SITES = ["Jemeluk Bay", "Sidem", "Bulaken", "Drop-off", "Pyramids"]
LINE_CHOICES = [("Detect automatically", "auto"),
                ("Orange line with black marks", "orange"),
                ("White measuring tape", "white")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GoPro transect strip mosaic")
        self.minsize(720, 640)
        self.q = queue.Queue()
        self.worker = None
        self.last_out = None
        self.v = {}
        self._build()
        self._load()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _var(self, key, default="", kind=tk.StringVar):
        self.v[key] = kind(value=default)
        return self.v[key]

    def _row(self, parent, r, label, widget, hint=""):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w",
                                           padx=(8, 6), pady=2)
        widget.grid(row=r, column=1, sticky="ew", pady=2)
        if hint:
            ttk.Label(parent, text=hint, foreground="#7D878B").grid(
                row=r, column=2, sticky="w", padx=6)

    def _build(self):
        pad = dict(padx=8, pady=4, sticky="nsew")
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)

        # --- video
        f = ttk.LabelFrame(root, text="1. Video")
        f.grid(row=0, column=0, columnspan=2, **pad)
        f.columnconfigure(1, weight=1)
        e = ttk.Entry(f, textvariable=self._var("video"))
        self._row(f, 0, "Video or photo folder", e)
        bf = ttk.Frame(f)
        bf.grid(row=0, column=2, padx=6)
        ttk.Button(bf, text="Video...", command=self._pick_video).pack(side="left")
        ttk.Button(bf, text="Photos...", command=self._pick_photos).pack(side="left")
        e = ttk.Entry(f, textvariable=self._var("out"))
        self._row(f, 1, "Output folder", e)
        ttk.Button(f, text="Browse...", command=self._pick_out).grid(
            row=1, column=2, padx=6)
        ttk.Label(f, text="Empty output folder = new folder next to the video",
                  foreground="#7D878B").grid(row=2, column=1, sticky="w")

        # --- line
        f = ttk.LabelFrame(root, text="2. Line and scale")
        f.grid(row=1, column=0, **pad)
        f.columnconfigure(1, weight=1)
        self._var("line", "auto")
        for i, (txt, val) in enumerate(LINE_CHOICES):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.v["line"],
                            command=self._line_changed).grid(
                row=i, column=0, columnspan=3, sticky="w", padx=8)
        r = len(LINE_CHOICES)
        self.e_mark = ttk.Entry(f, width=8, textvariable=self._var("mark_spacing", "1"))
        self._row(f, r, "Mark spacing (m)", self.e_mark, "orange line")
        self.e_tw = ttk.Entry(f, width=8, textvariable=self._var("tape_width", "13"))
        self._row(f, r + 1, "Tape width (mm)", self.e_tw, "white tape")
        self.e_ts = ttk.Entry(f, width=8, textvariable=self._var("tape_start"))
        self._row(f, r + 2, "Tape reading at start", self.e_ts, "m, or e.g. 49ft if read on the feet side")
        self.e_te = ttk.Entry(f, width=8, textvariable=self._var("tape_end"))
        self._row(f, r + 3, "Tape reading at end", self.e_te, "m, or e.g. 0 (tape end)")

        # --- lighting / frames
        f = ttk.LabelFrame(root, text="3. Lighting and frames")
        f.grid(row=1, column=1, **pad)
        f.columnconfigure(1, weight=1)
        ttk.Checkbutton(f, text="Torch used (even out the light spot)",
                        variable=self._var("torch", False, tk.BooleanVar)).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=8)
        ttk.Checkbutton(f, text="Remove blue/green colour cast",
                        variable=self._var("color", False, tk.BooleanVar)).grid(
            row=1, column=0, columnspan=3, sticky="w", padx=8)
        self._row(f, 2, "Start (s)", ttk.Entry(f, width=8, textvariable=self._var("start", "0")),
                  "skip the descent")
        self._row(f, 3, "End (s)", ttk.Entry(f, width=8, textvariable=self._var("end")),
                  "empty = end of video")
        self._row(f, 4, "Band height", ttk.Entry(f, width=8, textvariable=self._var("band", "0.12")),
                  "0.05 - 0.3")
        self._row(f, 5, "Width kept", ttk.Entry(f, width=8, textvariable=self._var("width", "1.0")),
                  "0.3 - 1.0")
        cb = ttk.Combobox(f, width=6, values=["1", "2", "3", "4"], state="readonly",
                          textvariable=self._var("step", "2"))
        self._row(f, 6, "Use every Nth frame", cb, "1 = slowest")
        ttk.Checkbutton(f, text="Sharp seams (fewer ghost copies of tall corals)",
                        variable=self._var("sharp", True, tk.BooleanVar)).grid(
            row=7, column=0, columnspan=3, sticky="w", padx=8)
        self._row(f, 8, "Central part kept", ttk.Entry(f, width=8, textvariable=self._var("crop")),
                  "empty = auto (0.6 photos, 1 video)")
        self._row(f, 9, "Max scale change", ttk.Entry(f, width=8, textvariable=self._var("scale_limit", "0.25")),
                  "0.25 = +-25%, spread over 2 m")

        # --- dive info
        f = ttk.LabelFrame(root, text="4. Dive information (printed on the images)")
        f.grid(row=2, column=0, columnspan=2, **pad)
        for c in (1, 4):
            f.columnconfigure(c, weight=1)
        fields = [("site", "Site", ttk.Combobox(f, values=SITES)),
                  ("transect", "Transect", ttk.Entry(f)),
                  ("depth", "Depth (m)", ttk.Entry(f)),
                  ("surveyor", "Surveyor", ttk.Entry(f)),
                  ("date", "Date", ttk.Entry(f)),
                  ("time", "Time", ttk.Entry(f))]
        for i, (k, lab, w) in enumerate(fields):
            w.configure(textvariable=self._var(k))
            r, c = divmod(i, 2)
            ttk.Label(f, text=lab).grid(row=r, column=c * 3, sticky="w", padx=(8, 6), pady=2)
            w.grid(row=r, column=c * 3 + 1, sticky="ew", pady=2)
        ttk.Label(f, text="Date and time are read from the video when you pick it",
                  foreground="#7D878B").grid(row=3, column=0, columnspan=5,
                                             sticky="w", padx=8)
        ttk.Label(f, text="Notes").grid(row=4, column=0, sticky="w", padx=(8, 6))
        ttk.Entry(f, textvariable=self._var("notes")).grid(
            row=4, column=1, columnspan=4, sticky="ew", pady=2)

        # --- run
        f = ttk.Frame(root)
        f.grid(row=3, column=0, columnspan=2, **pad)
        f.columnconfigure(1, weight=1)
        self.b_run = ttk.Button(f, text="Make strip", command=self._start)
        self.b_run.grid(row=0, column=0, padx=(0, 8))
        self.pb = ttk.Progressbar(f, maximum=1.0)
        self.pb.grid(row=0, column=1, sticky="ew")
        self.b_open = ttk.Button(f, text="Open results", state="disabled",
                                 command=self._open_out)
        self.b_open.grid(row=0, column=2, padx=(8, 0))

        self.logbox = tk.Text(root, height=10, wrap="word", font=("Consolas", 9))
        self.logbox.grid(row=4, column=0, columnspan=2, padx=8, pady=(0, 8),
                         sticky="nsew")
        root.rowconfigure(4, weight=1)
        self._line_changed()

    def _line_changed(self):
        kind = self.v["line"].get()
        self.e_mark.configure(state="normal" if kind in ("auto", "orange") else "disabled")
        for e in (self.e_tw, self.e_ts, self.e_te):
            e.configure(state="normal" if kind in ("auto", "white") else "disabled")

    # ------------------------------------------------------------- actions
    def _pick_video(self):
        p = filedialog.askopenfilename(
            title="GoPro video",
            filetypes=[("Videos", "*.mp4 *.MP4 *.mov *.MOV"), ("All files", "*.*")])
        if not p:
            return
        self.v["video"].set(p)
        ct = ts.video_local_time(p)
        if ct is not None:
            self.v["date"].set(ct.strftime("%Y-%m-%d"))
            self.v["time"].set(ct.strftime("%H:%M"))

    def _pick_photos(self):
        p = filedialog.askdirectory(title="Folder of transect photos (in order)")
        if p:
            self.v["video"].set(p)

    def _pick_out(self):
        p = filedialog.askdirectory(title="Output folder")
        if p:
            self.v["out"].set(p)

    def _open_out(self):
        if not self.last_out:
            return
        if sys.platform.startswith("win"):
            os.startfile(self.last_out)  # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", self.last_out])
        else:
            subprocess.Popen(["xdg-open", self.last_out])

    def _argv(self):
        g = lambda k: str(self.v[k].get()).strip()
        if not g("video"):
            raise ValueError("Choose a video file or a photo folder first.")
        a = [g("video"), "--line", g("line"), "--step", g("step"),
             "--band", g("band"), "--width", g("width"),
             "--start", g("start") or "0"]
        if g("out"):
            a += ["--out", g("out")]
        if g("end"):
            a += ["--end", g("end")]
        if g("line") in ("auto", "orange"):
            a += ["--mark-spacing", g("mark_spacing") or "1"]
        if g("line") in ("auto", "white"):
            a += ["--tape-width", g("tape_width") or "13"]
            if g("tape_start") and g("tape_end"):
                a += ["--tape-start", g("tape_start"), "--tape-end", g("tape_end")]
            elif g("tape_start") or g("tape_end"):
                raise ValueError("Fill both tape readings (start and end), or neither.")
        if self.v["torch"].get():
            a.append("--torch")
        if self.v["color"].get():
            a.append("--color")
        a += ["--blend", "sharp" if self.v["sharp"].get() else "feather"]
        if g("crop"):
            a += ["--crop", g("crop")]
        if g("scale_limit"):
            a += ["--scale-limit", g("scale_limit")]
        for k in ("site", "transect", "depth", "date", "time", "surveyor", "notes"):
            if g(k):
                a += [f"--{k}", g(k)]
        return a

    def _start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            argv = self._argv()
            args = ts.build_parser().parse_args(argv)
        except (ValueError, SystemExit) as e:
            messagebox.showerror("Check the settings",
                                 str(e) if str(e) not in ("", "2") else
                                 "A number field is not valid.")
            return
        self._save()
        self.logbox.delete("1.0", "end")
        self.pb["value"] = 0
        self.b_run.configure(state="disabled")
        self.b_open.configure(state="disabled")

        def work():
            try:
                res = ts.run(args, log=lambda m: self.q.put(("log", m)),
                             progress=lambda x: self.q.put(("prog", x)))
                self.q.put(("done", res))
            except Exception as e:  # show any failure in the window
                self.q.put(("error", str(e)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.logbox.insert("end", val + "\n")
                    self.logbox.see("end")
                elif kind == "prog":
                    self.pb["value"] = val
                elif kind == "done":
                    self.last_out = val.get("out")
                    self.b_run.configure(state="normal")
                    self.b_open.configure(state="normal")
                    self.pb["value"] = 1.0
                elif kind == "error":
                    self.logbox.insert("end", "ERROR: " + val + "\n")
                    self.b_run.configure(state="normal")
                    messagebox.showerror("Strip failed", val)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------ settings
    def _save(self):
        keep = {k: v.get() for k, v in self.v.items()
                if k not in ("video", "date", "time", "tape_start", "tape_end")}
        try:
            with open(SETTINGS, "w") as fh:
                json.dump(keep, fh, indent=1)
        except OSError:
            pass

    def _load(self):
        try:
            with open(SETTINGS) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return
        for k, val in d.items():
            if k in self.v:
                try:
                    self.v[k].set(val)
                except tk.TclError:
                    pass
        self._line_changed()


if __name__ == "__main__":
    App().mainloop()
