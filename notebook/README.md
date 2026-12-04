# Graph-only notebook

Run [01_graph_traffic_index.ipynb](01_graph_traffic_index.ipynb) in Colab. It compares a small GraphSAGE regressor with mean, median, and graph-statistics Ridge baselines on common geographic folds. See the root README for setup, output locations, and inference.

Then use [02_graph_features_traffic_index.ipynb](02_graph_features_traffic_index.ipynb) to compare an MLP, tuned Ridge and ExtraTrees using 47 engineered road-graph features. It reuses compatible GNN folds/results and saves to a separate Drive output directory. The first executed notebook is preserved.
