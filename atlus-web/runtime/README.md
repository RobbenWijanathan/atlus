# Live runtime data

These files are inputs to the Live server. The 12 C1 inference bundles contain model parameters and the original scorer manifests. They exclude optimizer state, training panels and simulation labels. The scorer checks file and protocol hashes on startup.

Each compressed JSON file holds one displayed graph with metric polylines, arcs and permitted structural connections. `maps.json` supplies its hash, domain size, trip pattern, demand levels and seed. The loader checks the compressed file before reconstructing the graph. The 42 C1 validation districts and 126 exploratory extracts have square request areas.

Road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), distributed under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).

Maintainers can recreate these files with `package_runtime.py` from the original C1 research workspace. Startup and Docker builds use the committed files directly.
