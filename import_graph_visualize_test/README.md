# Local road graph viewer

A small Python window using OSMnx, Matplotlib, and Tkinter. It opens Jakarta by default from `../dataset/roads/jakarta__indonesia.graphml`, using the existing file without copying or changing it. Road geometry and coordinates come from the GraphML; no download or internet connection is needed.

From your Atlus terminal, run:

```powershell
conda activate atlus-graphs
python import_graph_visualize_test/view_graph.py
```

If OSMnx or Matplotlib is missing, install the dependencies in the activated environment:

```powershell
python -m pip install -r import_graph_visualize_test/requirements.txt
```

In the viewer:

- **Open GraphML...** selects another local road GraphML file.
- **Pan** (crossed arrows) lets you drag the map.
- **Zoom** (magnifying glass) lets you draw a rectangle around an area.
- **Home** restores the full road network.
- **Save** exports the current view to an image. Use `outputs/` for saved images.

You can also supply a file directly:

```powershell
python import_graph_visualize_test/view_graph.py "dataset/roads/jakarta__indonesia.graphml"
```

Paths containing spaces should be quoted. The default Jakarta path works from any working directory. Other files should be road GraphML saved by OSMnx, with a CRS and node `x`/`y` coordinates. The prepared Jakarta graph is already cropped; the viewer shows the roads stored in that file.

If Tkinter is missing, run `conda install -n atlus-graphs -c conda-forge tk`, then reopen the viewer. The viewer requires a local desktop session; run it from your terminal rather than inside Colab.
