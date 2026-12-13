# Local road graph viewer

A small read-only GraphML viewer using OSMnx, Matplotlib and Tkinter. It opens **New York** by default from `dataset/roads/new_york__ny__united_states.graphml`. The graph's stored coordinates and geometry are displayed without downloading or modifying data.

Run from the repository root in a local desktop environment:

```powershell
conda activate atlus-graphs
python -m pip install -r graph_viewer/requirements.txt
python graph_viewer/view_graph.py
```

Open a specific city directly:

```powershell
python graph_viewer/view_graph.py "dataset/roads/skopje__north_macedonia.graphml"
```

Quote paths with spaces. The default file is resolved relative to the repository; an explicit relative path is resolved from your terminal's working directory. Inputs need a CRS and node `x`/`y` coordinates, such as the project's directed EPSG:4326 road graphs.

- **Open GraphML...** selects another local graph.
- **Pan**, **Zoom** and **Home** inspect or restore the view.
- **Save** exports the view as an image; use an ignored `outputs/` folder.

The current dataset contains 342 labeled cities plus preserved Lagos. Useful diagnostic examples are Skopje, Dhaka and San Jose, Costa Rica. The audit flags Skopje's unusual component structure and training-range values; the viewer helps inspect the supplied crop but does not establish that the graph is wrong. See the [current findings](../README.md#current-findings) and [audit notebook](../notebook/05_graph_data_audit.ipynb).

The viewer fits no model and predicts no commute or congestion effect. Displayed main roads are cropped samples, not complete city boundaries; geometric crossings do not necessarily imply connected junctions. Saved-model inference lives in `src/atlus/`, separately from this viewer.

If Tkinter is missing, install it in the active environment, for example `conda install -n atlus-graphs -c conda-forge tk`. Run the viewer locally rather than inside Colab.
