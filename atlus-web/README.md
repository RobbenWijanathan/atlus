# Run Atlus

Atlus has two modes. **Live** runs all 12 model variants and SUMO on your computer and lets you generate new maps. **Offline** opens a single file with the recorded comparisons.

## Presenting on the original Windows computer

Double-click **Atlus Live** on the desktop or **Start Atlus.cmd** in this folder. Wait for the browser to open and check for **Local** in the header. Keep the small Atlus window minimized. Double-clicking again reopens Live. Close the Atlus window after the last run to stop the server. No Codex, terminal or internet connection is required once the local research environment is installed.

The desktop shortcut points to this installation. Keep the project and its sibling research folders in place. The launcher tries local ports 8781 through 8800 and writes startup errors to `%LOCALAPPDATA%\Atlus\launcher.log`. If Live is unavailable, double-click **Atlus Offline.html** on the desktop. That standalone copy can also travel on a USB drive.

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

This verifies the 168 packaged map geometries and 336 recorded scenario settings. It compares fresh predictions and SUMO results for Jakarta light, Yerevan light and heavy, and Tunis heavy. It then checks the previews against the evaluated networks for street growth, C1 and the earlier classic generator. For native testing, set `ATLUS_URL` to the running local address and run `check_live.py` with the research Python environment. Wait until it finishes before running another comparison.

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
5. Choose **Generate** with seed 73412 and Distributed trips. Run Light, then Heavy. For a street edit, keep demand fixed and move Connectivity from 70 to 0. Wait for the new preview before evaluating.

### Short version for a live presentation

Run **Jakarta light** first. Use the **Tunis · heavy** shortcut for a recorded failure case, then run **Generate → Street growth → Light** for a fresh design. In rehearsal on the presentation machine, Jakarta took about 3 seconds and the default generated map about 4 seconds. Heavy Yerevan and Tunis took about 18–19 seconds each. These are example timings, including model preparation and SUMO, and will vary.

- **What does service measure?** Every requested trip contributes 0–100 points. The time from scheduled departure to arrival includes waiting, plus walking at both ends. At 4 km straight-line distance, 6 minutes or faster earns 100. The score falls linearly to zero at 24 minutes. Both thresholds scale with distance. Uncompleted trips earn zero. Completion is the percentage that arrived by the scoring cutoff.
- **How is error calculated?** It is the absolute difference from SUMO service before rounding. A single example can be unusually close. In the mixed ANN examples, Jakarta light differs by 0.53 points and Tunis heavy by 30.11 points.
- **What is live?** Real maps open with saved scores. After a successful comparison the trip summary says **Live**. The moving lines illustrate trip patterns independently. SUMO simulates the scenario and does not measure actual city traffic.
- **What is routing alone?** It estimates service using routes at free-flow speeds. The learned models use that estimate as an input. The validation chart compares each selected model against earlier SUMO runs.

## Road animation

The wave icon toggles illustrative journeys along the road lines. An independent fixed seed samples origin and destination pairs under the selected pattern. The app rotates through routable journeys from 384 sampled requests per map and pattern, checked against the compiled graph’s one-way links and PFA turns. A street stays dark if no sampled route uses it. Longer routes generally take longer to animate. It clips partial first and last roads. Amber is Inbound, green Local, violet Cross and blue Distributed. The animation does not use SUMO runs, model scores, vehicle positions or traffic volumes. Timing and colors are decorative. Reduced motion disables autoplay.

For the illustration, each map uses separated peaks of accessible street length as neighborhood centers. Local favors short trips within one neighborhood. Distributed spreads trips more broadly. Cross favors longer trips between districts through the interior. Inbound favors several dense areas where available. The animation samples these journeys independently and never supplies trips to scoring.

For evaluation on the 2.5 km generated square, Local samples endpoints 250–750 m apart, Distributed samples 750–1,500 m and Cross samples 1,500–2,500 m. Inbound uses the Distributed distance band and requests destinations within 250 m of a dense street district. These are straight-line distances before snapping to roads. The district is the peak of accessible road length on a 50 m grid smoothed with a 150 m Gaussian standard deviation. It is a proxy for activity. Model routing and SUMO share this single district. Changing streets can shift the target, so use a different pattern to hold requested locations fixed across street edits. Real maps retain the original scenario definitions.

## Error chart

The bars count one observation per validation map (87 districts and two whole footprints). Each absolute difference compares a saved prediction to the first SUMO repeat, matching the app convention. The chart counts strictly smaller errors using full precision. Bins include their left boundary and exclude their right boundary. The final bin includes every error of at least ten points. For generated and catalog maps this is an external reference distribution. Population and network coverage differ.

For the original study mean absolute error, first average the two SUMO service values per map. Take the absolute error against that target, average within each geographic group and then give each group equal weight. The routing-only comparison uses the same procedure. It uses two independent samples of 1,024 requests, static routes, access time and free-flow driving time. This score is independent of the demand level for a fixed map and trip pattern. The SUMO target changes with demand, so the baseline error changes too. Comparing these averages measures performance relative to using the shared routing input alone. It cannot isolate which learned features were responsible.

For example, Jakarta's routing estimate is 25.72. The mixed ANN predicts 22.07 against 21.53 from the first light SUMO run. In the Tunis example the routing estimate is 58.15, the mixed ANN predicts 50.30 and heavy SUMO gives 20.19. Neither comparison measures actual city traffic.

## Real map sources

Both sources use OpenStreetMap road geometry. The 42 C1 validation districts span 12 cities. The additional 126 cities are exploratory major-road samples from development catalog groups outside C1. Qualification tries 5, 3 and 7 km squares in order, retains complete links and requires 40–2,600 arcs, a successful light comparison and at least one arrival. This selection affects representativeness. The faint layer uses nearby geometry in the same coordinates and never adds routes to the simulation.

In the original research workspace, run source_audit.py to check training overlap, prediction coverage and trip counts. For a rebuild use the project environment and run catalog.py for Jakarta, build_samples.py for the sample cache, heavy.py to resume missing heavy runs, pack_samples.py, context.py, benchmark.py, road_directions.py and offline.py. The builder reuses existing sample files. Refresh the cache if models, graphs or scoring assumptions change.

## Generate

In **Generate**, choose **Street growth** (default) or **Legacy C1**. Both use the live scoring pipeline. The seed is shared, and each editor keeps its settings when you switch.

**Legacy C1** uses the original synthetic C1 layout code. Select Grid, Organic, Hierarchy, Mixed or Radial. A side of n means n × n nodes. Radial uses n rings with n nodes each. Crossings are links across the central split, highlighted in gold. Extra links controls the fraction of optional roads kept. One-way requests can be infeasible if too few redundant paths exist. The map width sets the trip budget.

**Street growth** grows roads in a 2.5 km square. Light requests 125 trips and Heavy requests 2,000. Release a slider to refresh the preview. Evaluate runs all 12 variants and SUMO on the same directed road graph. The table shows four variants at a time, grouped by training data.

- **Street property** gives access to 18 primary settings. **Advanced** adds 13 settings, including **Experimental** local alignment. Six properties also use a shared **Distribution** slider that remembers a separate position for each property. The property menu puts city structure first, followed by geometry and direction. Switching properties and closing Advanced preserves edited values. A dot marks active advanced edits. **Reset property** restores the selected property's settings including hidden ones. Reloading restores all defaults.
- Strength sets the overall tendency. For street density this is a road length budget. Variation sets neighborhood differences. With zero variation, shape and patch size have no effect. At the minimum or maximum strength, bounded preferences are constant. Connectivity uses the reference shape. One-way streets have a single strength slider.
- The button shows when a preview or evaluation is running. On a rebuild, the previous network dims and the map replays four recorded growth stages while preparing routes. The stages show actual intermediate geometry and play after the generator returns. Local edits skip the replay, as does reduced motion.
- With the same seed, a brief gold trace marks new or altered geometry and directions. Faded coral marks previous positions. The comparison samples short sections and can miss sub-meter changes. An exact match in displayed geometry and directions shows **Streets unchanged**.
- **Distribution** works for Street density, Right angles, Smoothness, Branch preference, Street hierarchy and Local alignment. For the last two, enable Advanced. Raise Concentration or Local variation above zero. Click a label for an exact stop or drag to blend neighboring shapes. At the midpoint, a cell at the 90th percentile receives the average of the two 90th-percentile values. This keeps spatial ranks and the target mean. The stops are a convenient path through shapes, with no universal ordering by tail weight.
- **Uniform** gives equally frequent values over a range. Set variation to zero for the same value everywhere. **Normal** uses a bell curve truncated at three standard deviations on either side. **Exponential** decays over five scale lengths. **Power law** uses a positive bounded interval with density proportional to x⁻². These are distributions of local input values on a finite grid. They make no claim about the degree distribution of the road network.
- Variation scales the available half-width or range of the first three named shapes at the chosen mean. For Power law it scales the log ratio of the upper to lower endpoint. The actual standard deviation can change between shapes. Bounds can make some shapes look alike near extreme means. The histogram rescales to show named shapes and blends. Read the endpoints to compare ranges. The patch preview keeps a fixed color scale.
- **Custom** restores saved manual settings. **Skewness** moves toward a longer low or high tail within the feasible range. Street density has this control directly. Right angles and Branch preference expose it in Advanced. **Tail weight** varies the standardized fourth moment at the current skew. Both use relative slider positions with 50 at the reference. The histogram caption reports actual skewness and kurtosis across 4,096 cells. A midpoint of 50 can have nonzero skew, especially for density.
- **Patch size** changes how values cluster geographically without changing their histogram. The small square shows higher inputs in darker teal. Density uses multiples of average intensity. The road budget sets total length separately.
- The Custom distribution solver fits a bounded exponential of a quartic polynomial by matching four moments on a quadrature grid. The reference skew and fourth moment come from a beta distribution on the working interval with the requested first two moments. Its support stays within physical bounds and trims distant tails for numerical stability. Slider extremes stay inside the attainable moment limits. Quantile sampling introduces small numerical errors, especially at extreme settings. Run `python check_profiles.py` to test bounds, reference cases and response curves. Changing the input distribution changes which streets grow, so existing seeds may look different from earlier builds.
- The previews describe inputs. A change may leave the finished streets unchanged, especially when optional links and directions depend on discrete choices.

- These are hypothetical networks. The frozen version allows streets to continue through ordinary junctions. There is no flyover model. The scope for presentation is preview, evaluation and replay. Defer further geometry changes unless they block the demo.

### Previous layout fallback

Open the same address with `/#classic` and reload. Remove the fragment and reload to return to street growth. The following controls and city_test.py apply only to this fallback.

The earlier generator builds continuous streets across one to five centers. Change the seed to explore a new layout. Landscape sets the available land. Streets changes the alignment of the same underlying block network. Density changes the subdivision and can move the centers and banks. Width sets the physical scale and the number of requests.

- **River** has one to five bridges, shown in gold. With One-way at 0%, changing only Bridges preserves the other streets, trip seed, land and centers. With one-way streets enabled the direction assignment may change.
- **Tune streets** sets the maximum number of circuits around each center, how many optional links survive, and the requested one-way share. Space limits the rings. Essential connections stay two-way where removing a direction would break reachability.
- Brighter roads show the connecting avenues and circuits reserved during generation. They have no extra lanes, speed or priority from their color. The dots mark centers. Inbound targets the first center. The other trip patterns still use C1 sampling.
- Trips start and end on land. The original 500 m access rule uses distance to a road and can snap across water. Only the driving network enforces the bridge constraint. Generated maps are hypothetical experiments with no claim of real-world accuracy.

The algorithm combines a warped block network, continuous avenues, local radial deformations, a connected backbone and optional infill. The shared street alignment takes inspiration from [Chen et al., Interactive Procedural Street Modeling](https://www.research-collection.ethz.ch/entities/publication/77cf7b2f-dd0e-4d9a-9e1e-cbba291e432a). It does not implement their full algorithm. Earlier region and profile experiments remain in the research code. Their controls are retired from the app.

Run `docker compose exec web python city_test.py` to check geometry, connectivity, bridge changes and repeatability. Add `--live` to run four fresh model and SUMO comparisons instead.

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
