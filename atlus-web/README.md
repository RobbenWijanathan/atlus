# Run Atlus

Atlus has two modes. **Live** runs all 12 model variants and SUMO on your computer and lets you generate new maps. **Offline** opens a single file with the recorded comparisons.

## Live from a fresh clone

Install Git and Docker with the Compose plugin. Start Docker with Linux containers enabled. The image targets Linux x86-64 and runs on CPU. The first build needs an internet connection and several GB of available disk space. Python, model weights, map data and SUMO are supplied by the checkout and the build. There is no database, API key or separate research checkout to configure.

```sh
git clone --depth 1 https://github.com/RobbenWijanathan/atlus.git
cd atlus/atlus-web
docker compose up --build
```

Wait for **Atlus ready**. Open [http://localhost:8765](http://localhost:8765) on the same computer. The header should say **Local**. Keep the terminal open.

1. Select **Real → Jakarta → Light**. The first scores are recorded so the map opens immediately.
2. Click **Run live comparison**. The trip summary changes to **Live** when inference and SUMO finish. The reference service should be about **21.53** with **184 of 250** trips completed.
3. Select **Generate**, adjust a layout, then click **Generate and evaluate** to run a new scenario.

Stop with **Ctrl+C**. From the same folder run `docker compose up` next time, or `docker compose up --build` after pulling changes. To remove the container and its network run `docker compose down`.

### Check the installation

With Live running and idle, open another terminal in `atlus/atlus-web` and run

```sh
docker compose exec web python check_live.py
```

This verifies the 168 map geometries and 336 recorded scenario settings, compares fresh predictions and SUMO results for Jakarta and Yerevan, then generates and evaluates a new map. Wait until it finishes before running another comparison.

### Troubleshooting

- **Port 8765 in use.** Create a file named `.env` in `atlus-web` with the line `ATLUS_PORT=8766`. Start Compose again and open [http://localhost:8766](http://localhost:8766).
- **Archive mode.** Open the localhost link above. Double-clicking an HTML file always uses Offline mode.
- **No response.** Check `docker compose ps` and `docker compose logs --tail 50 web`. The first image build downloads CPU libraries. Wait for the server to start.
- **Windows.** After Docker starts, `Start Atlus.cmd` can run Compose in a fresh checkout. On the original research machine it can also launch the existing native environment.
- **ARM hosts.** The supplied image requires x86-64 emulation on ARM. Native ARM builds have not been verified.

Live binds to the host loopback address and handles one comparison at a time. It is intended for local use. The [runtime data](runtime/README.md) includes inference parameters and the graphs used in the menu. Regenerating the research assets requires the original research environment.

## Offline

[Download Atlus Offline.html](https://github.com/RobbenWijanathan/atlus/raw/refs/heads/main/atlus-web/Atlus%20Offline.html) or open it from the cloned `atlus-web` folder. No installation is needed. **Archive mode** shows recorded light and heavy results for 168 maps. Generation and fresh runs are disabled.

Road geometry © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License.

## Rehearsal

1. Start on **Real → Jakarta → Light → Mixed training**. Bright roads form the scored 5 × 5 km major-road extract. Toggle surrounding roads for orientation. Pan by dragging and zoom with the wheel. Click **Run live comparison** to repeat the recorded comparison with the same seed.
2. The trip summary under the SUMO row shows trip outcomes. Explain why SUMO service is 21.53. Of 250 trips, 184 arrived, 24 were outside road access and 42 had no route. The sample omits local streets and cuts connections at the boundary. Avoid interpreting this as measured Jakarta congestion.
3. Filter by **C1 validation** and search **Yerevan**. Select 6.55 km². The mixed ANN predicts 42.56 and SUMO gives 42.49 under light demand. Under heavy demand SUMO falls to 22.16 while the ANN predicts about 40. Validation informed model selection.
4. Scroll below the scores to **Prediction error**. Use **Average validation error** for the study benchmark. Switch model tabs to see where a single error falls among 89 real validation maps under the chosen training setting and load. **Tunis · heavy** loads a large miss and **Jakarta · light** returns to a close prediction. Both shortcuts restore mixed training and a recorded run. These examples were chosen to illustrate a contrast, so avoid using either to summarize accuracy.
5. Choose **Generate**, keep three regions and compare Mesh with Tree at the same seed. Edit regions by letter. Choose one region to explore irregular rings, multiple centers and reference profiles.

## Road animation

The wave icon toggles illustrative journeys along the road lines. An independent fixed seed samples origin and destination pairs under the selected pattern. The app uses up to 48 routable paths, checked against the compiled graph’s one-way links and PFA turns. It clips partial first and last roads. Amber is Inbound, green Local, violet Cross and blue Distributed. The animation does not use SUMO runs, model scores, vehicle positions or traffic volumes. Timing and colors are decorative. Reduced motion disables autoplay.

## Error chart

The bars count one observation per validation map (87 districts and two whole footprints). Each absolute difference compares a saved prediction to the first SUMO repeat, matching the app convention. The chart counts strictly smaller errors using full precision. Bins include their left boundary and exclude their right boundary. The final bin includes every error of at least ten points. For generated and catalog maps this is an external reference distribution. Population and network coverage differ.

For the original study mean absolute error, first average the two SUMO service values per map. Take the absolute error against that target, average within each geographic group and then give each group equal weight. The routing-only comparison uses the same procedure. It uses two independent samples of 1,024 requests, static routes, access time and free-flow driving time. This score is independent of the demand level for a fixed map and trip pattern. The SUMO target changes with demand, so the baseline error changes too. Comparing these averages measures performance relative to using the shared routing input alone. It cannot isolate which learned features were responsible.

For example, Jakarta's routing estimate is 25.72. The mixed ANN predicts 22.07 against 21.53 from the first light SUMO run. In the Tunis example the routing estimate is 58.15, the mixed ANN predicts 50.30 and heavy SUMO gives 20.19. Neither comparison measures actual city traffic.

## Real map sources

Both sources use OpenStreetMap road geometry. The 42 C1 validation districts span 12 cities. The additional 126 cities are exploratory major-road samples from development catalog groups outside C1. Qualification tries 5, 3 and 7 km squares in order, retains complete links and requires 40–2,600 arcs, a successful light comparison and at least one arrival. This selection affects representativeness. The faint layer uses nearby geometry in the same coordinates and never adds routes to the simulation.

In the original research workspace, run source_audit.py to check training overlap, prediction coverage and trip counts. For a rebuild use the project environment and run catalog.py for Jakarta, build_samples.py for the sample cache, heavy.py to resume missing heavy runs, pack_samples.py, context.py, benchmark.py, road_directions.py and offline.py. The builder reuses existing sample files. Refresh the cache if models, graphs or scoring assumptions change.

## Multiple regions

The generator partitions the map into 2–6 regions using seeded Voronoi cells. Each has fixed boundary nodes and an independent spatial graph with 56–100 nodes. Vary regions changes local settings, and Reseed region changes one local seed. Apply settings to all preserves different local seeds. The main seed and region count control the partition. White links connect region pairs and gold roads indicate orbital routes. The beltway option also rescales the interior to make space for the perimeter, so use Tree versus Mesh for a fixed-geometry comparison.

The generator composes two scales. Local subcenters influence point placement, while orbital roads surround each region's center. The C1 travel demand remains independent of these hubs. Scores are experimental. Run metro_test.py to reproduce four simulation comparisons or use --sweep for structural testing. The archive still contains 16 generated examples for verification alongside the 42 real districts.

## One region and spatial controls

The spatial generator uses dispersed point sampling, a Delaunay candidate graph, forced orbital links, a weighted connected backbone and additional edges to approximate the requested mean degree. The rings share a deformed boundary around the map origin. Spokes and branching are preferences. Bridges remain two-way. Reference profiles influence the spatial sampling grid, directional preferences and degree targets. The generator exchanges optional edges to approximate the reference frequencies of nodes with 1, 2, 3, 4 or 5+ distinct neighbours. It does not infer rings from the reference city, recreate its physical layout or predict observed congestion. Adding rings to a reference design is a user-defined experiment.

In the research workspace, run profiles.py to rebuild profiles.json from 342 catalog GraphML extracts. The measurements collapse parallel and opposite arcs into one physical endpoint pair and omit loops and isolated nodes. Run spatial_test.py with the project Python to exercise six scenarios through all models and SUMO. The --sweep option checks 100 combinations for planarity, connectivity and road count. The --profiles option checks one fixed design per catalog city. All 342 generated successfully. Median total variation distance for the degree distribution was 0.0074 and maximum 0.0899 at that seed. This measures fit to a target used during generation, not independent realism or model accuracy.

## What can be claimed

The app approximates simulated passenger-car service under C1 demand, access, priority and scoring assumptions. It cannot establish actual city traffic, citywide performance from a district, or the consequence of a planning intervention. Each model receives a common static routing estimate based on two banks of 1,024 sampled requests. No SUMO outcome is used as a model input. The numerical and tree models also use computed features. The graph model and CNN consume spatial features.

Service gives each requested journey 0–100 points. The reference time in seconds is 0.09 times straight-line distance in metres. An arrival by the cutoff gets full credit up to the reference time and then linearly declining credit down to zero at four times that time, including access and departure delays. Failures get zero. Completion counts arrivals by the cutoff. Error is the absolute service difference from the displayed single simulation, using unrounded scores. Repeating a live run repeats the same seed. These examples do not replace aggregate evaluation across independent maps and simulation seeds.

## Evidence and scope

- check_library.py rebuilt features and static routing inputs from all 58 selected graphs and reproduced all 1,392 model-scenario pairs within 0.000016 points. See library-check.json.
- limited.json repeats the 18 runs in Linux x86-64 Docker under a two-CPU quota and 8 GiB memory cap. The single worker recorded a container peak of 389 MiB. Prediction time including shared preprocessing had a median of 0.568 s and simulation pipeline time a median of 3.845 s (0.674–21.532 s). Every simulated service and completion value matched Windows. No simultaneous visitors, ARM server or cloud networking were tested. To reproduce from the workspace root, build with `docker build -t atlus-bench:local atlus-web/deploy` and execute `./atlus-web/deploy/benchmark.ps1` in PowerShell.

- verify.py checks all 12 scoring bundles against the archived assessment predictions using their saved input features. replay.json records 119 validation maps, 238 endpoint scenarios and 2,856 model-scenario pairs. Maximum deviation was 0.000031 points. No confirmation cases were used.
- coverage.csv covers 342 catalog identifiers with road files. C1 development graphs and at least one first-trial receipt exist for 36 cities, 12 in validation. The original verification library selects validation maps with 100–2,500 directed arcs and at most 250 light requests. It has 42 districts across those 12 cities and 16 synthetic networks. The synthetic archive is excluded from the picker. Raw road files alone do not demonstrate scoring compatibility.
- bench.py recomputes the inputs for four archived networks and checks scores against both the prediction banks and SUMO receipts at both demand endpoints. Five additional designs use fresh generator seeds. bench.json contains the 18 Windows runs. Median shared preparation was 0.577 s, model calls together 0.067 s, total predictions 0.671 s and simulation pipeline 3.109 s. Times exclude application startup, graph construction and browser rendering. Each median is calculated separately. These are single measurements per scenario, not service guarantees.
- smoke.cjs uses Playwright Core with Edge to exercise all modes, compare recorded and live results, and check Offline mode. Run with node from this directory while the server is running. Rebuild the library with library.py after verify.py and regenerate the Offline file using offline.py after any UI changes. Use the sibling atlus/.venv Python for research scripts.
- This is a loopback demo for one presenter. It uses a small Python HTTP server and a static Canvas UI. Do not expose it to the internet. Public hosting still requires isolated workers, abuse limits, persistent job state, asset review, deployment approval and tests on the selected host. No cloud account has been provisioned.
