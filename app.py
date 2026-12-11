"""Graphical interface (Tkinter) for discriminant.py - logic unchanged.
Run:  python3 app.py   (in the same folder as discriminant.py)"""
import csv
import io
import contextlib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from discriminant import DiscriminantAnalysis   # the original code, unchanged


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Discriminant Analysis (Fisher)")
        self.geometry("1100x700")

        self.header, self.rows = [], []
        self.model = None
        self.feature_names = []
        self.entries = []

        self._build_left()
        self._build_right()

    # ------------------------------------------------------------ layout
    def _build_left(self):
        f = ttk.Frame(self, padding=10)
        f.pack(side="left", fill="y")

        ttk.Label(f, text="1. Data", font=("", 11, "bold")).pack(anchor="w")
        ttk.Button(f, text="Load a CSV file", command=self.load_csv).pack(fill="x", pady=2)
        ttk.Button(f, text="Use the Iris example", command=self.load_iris).pack(fill="x", pady=2)
        self.file_lbl = ttk.Label(f, text="No data loaded", foreground="gray", wraplength=220)
        self.file_lbl.pack(anchor="w", pady=4)

        ttk.Label(f, text="2. Group column (class)", font=("", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.target_var = tk.StringVar()
        self.target_cb = ttk.Combobox(f, textvariable=self.target_var, state="readonly")
        self.target_cb.pack(fill="x", pady=2)

        ttk.Label(f, text="3. Prior probabilities", font=("", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.priors_var = tk.StringVar(value="equal")
        ttk.Radiobutton(f, text="equal (SPSS default)", variable=self.priors_var, value="equal").pack(anchor="w")
        ttk.Radiobutton(f, text="size (group sizes)", variable=self.priors_var, value="size").pack(anchor="w")

        ttk.Button(f, text="Run analysis", command=self.run).pack(fill="x", pady=15)
        self.status = ttk.Label(f, text="", wraplength=220)
        self.status.pack(anchor="w")

    def _build_right(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(side="right", fill="both", expand=True, padx=5, pady=5)

        # Results
        t1 = ttk.Frame(self.nb)
        self.nb.add(t1, text="Results")
        self.text = tk.Text(t1, font=("Courier", 10), wrap="none")
        sb = ttk.Scrollbar(t1, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)

        # Plot
        t2 = ttk.Frame(self.nb)
        self.nb.add(t2, text="Plot")
        self.fig = Figure(figsize=(6, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=t2)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Prediction
        self.t3 = ttk.Frame(self.nb, padding=15)
        self.nb.add(self.t3, text="Prediction")
        ttk.Label(self.t3, text="Run the analysis first.").pack()

    # -------------------------------------------------------------- data
    def _set_data(self, header, rows, label):
        self.header, self.rows = header, rows
        self.target_cb["values"] = header
        self.target_var.set(header[-1])
        self.file_lbl.config(text=f"{label}\n{len(rows)} rows, {len(header)} columns")

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv *.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8-sig") as fh:
                sample = fh.read(2048)
                fh.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                except csv.Error:
                    dialect = csv.excel
                data = [r for r in csv.reader(fh, dialect) if r]
            header, rows = data[0], data[1:]
            self._set_data(header, rows, path.split("/")[-1])
        except Exception as e:
            messagebox.showerror("Error", f"Could not read the file:\n{e}")

    def load_iris(self):
        try:
            from sklearn.datasets import load_iris
        except ImportError:
            messagebox.showerror("Error", "scikit-learn is not installed.")
            return
        d = load_iris()
        header = list(d.feature_names) + ["species"]
        rows = [[str(v) for v in x] + [str(d.target_names[t])] for x, t in zip(d.data, d.target)]
        self._set_data(header, rows, "Iris (example)")

    # --------------------------------------------------------------- run
    def run(self):
        if not self.rows:
            messagebox.showwarning("Warning", "Load some data first.")
            return
        t = self.header.index(self.target_var.get())
        feat_idx, skipped = [], []
        for j, name in enumerate(self.header):
            if j == t:
                continue
            try:
                [float(r[j]) for r in self.rows]
                feat_idx.append(j)
            except (ValueError, IndexError):
                skipped.append(name)
        if not feat_idx:
            messagebox.showerror("Error", "No numeric variables found.")
            return

        X = np.array([[float(r[j]) for j in feat_idx] for r in self.rows])
        y = np.array([r[t] for r in self.rows])
        names = [self.header[j] for j in feat_idx]

        try:
            model = DiscriminantAnalysis(self.priors_var.get()).fit(X, y)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                model.summary(X, y, names)
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed:\n{e}")
            return

        self.model, self.feature_names, self.X, self.y = model, names, X, y
        self.text.delete("1.0", "end")
        self.text.insert("end", f"Groups: {', '.join(map(str, model.classes_))}\n")
        self.text.insert("end", f"Variables: {', '.join(names)}\n")
        if skipped:
            self.text.insert("end", f"(non-numeric columns ignored: {', '.join(skipped)})\n")
        self.text.insert("end", "\n" + buf.getvalue())
        self.status.config(text="Analysis complete.")
        self._plot()
        self._build_predict()

    # -------------------------------------------------------------- plot
    def _plot(self):
        m = self.model
        S = m.transform(self.X)
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        for c in m.classes_:
            pts = S[self.y == c]
            if S.shape[1] >= 2:
                ax.scatter(pts[:, 0], pts[:, 1], label=str(c), s=20)
            else:
                ax.scatter(pts[:, 0], np.zeros(len(pts)), label=str(c), s=20)
        ax.set_xlabel("Discriminant function 1")
        ax.set_ylabel("Discriminant function 2" if S.shape[1] >= 2 else "")
        ax.set_title("Discriminant scores")
        ax.legend()
        ax.grid(alpha=0.3)
        self.canvas.draw()

    # ----------------------------------------------------------- predict
    def _build_predict(self):
        for w in self.t3.winfo_children():
            w.destroy()
        ttk.Label(self.t3, text="Enter the values of a new individual:",
                  font=("", 11, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.entries = []
        for i, n in enumerate(self.feature_names, 1):
            ttk.Label(self.t3, text=n).grid(row=i, column=0, sticky="w", pady=2)
            e = ttk.Entry(self.t3, width=15)
            e.grid(row=i, column=1, padx=8)
            self.entries.append(e)
        r = len(self.feature_names) + 1
        ttk.Button(self.t3, text="Predict", command=self.predict).grid(row=r, column=0, columnspan=2, pady=10)
        self.pred_lbl = ttk.Label(self.t3, text="", font=("", 13, "bold"))
        self.pred_lbl.grid(row=r + 1, column=0, columnspan=2)

    def predict(self):
        try:
            x = np.array([[float(e.get().replace(",", ".")) for e in self.entries]])
        except ValueError:
            messagebox.showerror("Error", "Enter valid numbers.")
            return
        self.pred_lbl.config(text=f"Predicted group: {self.model.predict(x)[0]}")


if __name__ == "__main__":
    App().mainloop()