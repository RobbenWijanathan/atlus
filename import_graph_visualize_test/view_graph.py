"""Open a local road GraphML in a simple OSMnx + Tkinter viewer."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import osmnx as ox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


DEFAULT_GRAPH = Path(__file__).resolve().parents[1] / "dataset/roads/richmond__va__united_states.graphml"


def draw_graph(path, axes):
    """Read the original coordinates and road geometry; do not modify the file."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GraphML file not found:\n{path}")
    graph = ox.load_graphml(path)
    if not graph.number_of_nodes() or not graph.number_of_edges():
        raise ValueError("This graph has no roads to display.")
    if "crs" not in graph.graph or any("x" not in data or "y" not in data for _, data in graph.nodes(data=True)):
        raise ValueError("Choose an OSMnx road GraphML with a CRS and x/y node coordinates.")

    axes.clear()
    ox.plot_graph(
        graph, ax=axes, bgcolor="white", node_size=0,
        edge_color="#263238", edge_linewidth=0.8, show=False, close=False,
    )
    return graph


def main(initial_path=DEFAULT_GRAPH):
    window = tk.Tk()
    window.title("Road graph viewer")
    window.geometry("1000x850")
    window.minsize(640, 480)

    controls = ttk.Frame(window, padding=8)
    controls.pack(fill=tk.X)
    status = tk.StringVar(value="Choose a GraphML file")

    figure = Figure(figsize=(8, 8), dpi=100, facecolor="white")
    axes = figure.add_subplot(111)
    axes.set_axis_off()
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    canvas = FigureCanvasTkAgg(figure, master=window)
    toolbar = NavigationToolbar2Tk(canvas, window, pack_toolbar=False)
    toolbar.pack(side=tk.BOTTOM, fill=tk.X)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    current_folder = Path(initial_path).expanduser().resolve().parent

    def load_file(path):
        nonlocal current_folder
        status.set("Loading graph...")
        window.update_idletasks()
        try:
            graph = draw_graph(path, axes)
            canvas.draw()
            toolbar.update()
            toolbar.push_current()
        except Exception as error:
            status.set("Could not open graph. Choose another file.")
            messagebox.showerror("Cannot open GraphML", str(error), parent=window)
            return
        path = Path(path).expanduser().resolve()
        current_folder = path.parent
        city = graph.graph.get("city", path.stem)
        window.title(f"Road graph viewer - {city}")
        status.set(f"{city}  |  {graph.number_of_nodes():,} nodes  |  {graph.number_of_edges():,} directed edges")

    def choose_file():
        path = filedialog.askopenfilename(
            parent=window, title="Open a road graph", initialdir=current_folder,
            filetypes=[("GraphML files", "*.graphml"), ("All files", "*.*")],
        )
        if path:
            load_file(path)

    ttk.Button(controls, text="Open GraphML...", command=choose_file).pack(side=tk.LEFT)
    ttk.Label(controls, textvariable=status).pack(side=tk.LEFT, padx=12)
    load_file(initial_path)
    window.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphml", nargs="?", type=Path, default=DEFAULT_GRAPH,
                        help="GraphML path; defaults to the prepared Jakarta graph")
    main(parser.parse_args().graphml)
