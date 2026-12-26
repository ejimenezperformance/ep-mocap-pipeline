# EP Mocap Pipeline

**Headline: one pipeline ingests raw C3D from two different motion-capture systems (OptiTrack 240 Hz in meters, Vicon 200 Hz in mm), checks quality, filters, detects events and stores full time series plus point-of-interest metrics. 1,002 throws, 778,375 frames. The detected ball release agrees with an independent reference within a median of 5 ms, and pitcher metrics land within one SD of the published study on the same athletes.**

![Pipeline summary](figures/pipeline_summary.png)

| Check (independent reference) | Result |
|:--|:--|
| Release from hand speed vs Vicon release event: offset learned on subject 1, tested on subject 2 | median **5 ms**, 90th pct 15 ms (n = 440) |
| Release from ball marker vs Vicon release event | median **5 ms** (n = 863) |
| Rear-foot off from markers vs force-plate unloading: offset learned on S1, tested on S2 | median 33 ms, 90th pct 64 ms (n = 138) |
| Peak pelvis angular velocity vs Marsh et al. 2018 (same pitchers, 15 pitchers) | 696 vs 733 °/s (−0.36 SD) |
| Peak trunk angular velocity vs Marsh et al. 2018 | 1,027 vs 966 °/s (+0.64 SD) |
| Orchestration | Airflow 3.1.8 `dags test`: all 5 tasks succeeded |

**Question:** *Can raw, noisy motion-capture data from different vendors be turned automatically into one trustworthy store of time-series signals and summary metrics, with every quality problem caught and every derived event checked against an independent sensor?*

---

## Findings

1. **The two systems disagree on almost everything a pipeline depends on (`CONFIRMED`).**

   | | Driveline | Ozkaya |
   |:--|:--|:--|
   | System | OptiTrack Motive | Vicon Nexus |
   | Rate | 240 Hz | 200 Hz markers, 1000 Hz force plates |
   | Units | m | mm |
   | Labels | `Skeleton2_RSHO`, plus many `Unlabeled_*` trajectories | `RSHO`, arm clusters, `*67`-style unlabeled |
   | Events | none | 3 per trial |

   Canonical marker maps in `config/pipeline.yaml` make everything after ingest system-agnostic.

2. **Vicon event labels do not mean what they say (`CONFIRMED`).** In every sampled trial the order in time is "Foot Strike" → "Event" → "Foot Off". Per the data descriptor, the three events are start of movement, ball release and end. The pipeline maps them by time order. Taking the labels at face value would put "foot strike" at the start of the movement.

3. **QA by system.** Results:
   - Driveline: 6 PASS / 62 WARN / 34 FAIL.
   - Ozkaya: 794 PASS / 73 WARN / 33 FAIL.

   Main Driveline failure reasons were missing toe markers (20 marker failures), a missing hand marker (5) and pelvis label swaps (3). Main Ozkaya failure reasons were missing ASIS markers (23). A throw can have more than one reason. The source's own codes (missing marker, force-plate fail) are carried as warnings.

4. **Pitchers' pelvis markers move with the skin (`CONFIRMED`).** In the pitchers, the distance between the two ASIS markers varies by a median of **6.6%** within a throw. The change is smooth, about 3% frame to frame. Real label swaps show up as sudden jumps (up to 95% in one frame). QA now separates the two cases: a jump >15% fails the trial, a smooth CV >5% is a warning. See Decisions.

5. **Ozkaya's lead foot never leaves the ground (`CONFIRMED`).** In this task the rear foot lifts while the lead foot stays planted. So the event both sensors can see is the rear-foot off, and that is what is validated against the force plates. The marker-based foot event is about 30 ms late on average, because a foot unloads before it visibly rises. **For foot events, use force plates when they exist.**

6. **Novices reach peak hand speed after release (`CONFIRMED`, Ozkaya only).** The 3rd-metacarpal marker peaks **30 ms after** the Vicon release event, consistently: learned on one subject, it predicts the other within 5 ms. Because the pitchers (Driveline) are a different population, the offset is **not** transferred. There, release = peak hand speed (an unvalidated proxy, the same rule the author's replication repo used).

7. **Hand speed depends on the filter; trunk metrics barely do (`CONFIRMED`).** Driveline peaks at 13.4 Hz / 20 Hz / chosen cutoff (27–30 Hz):

   | Metric | 13.4 Hz | 20 Hz | Chosen (27–30 Hz) | Change |
   |:--|--:|--:|--:|--:|
   | Pelvis (°/s) | 662 | 674 | 685 | +3% |
   | Trunk (°/s) | 999 | 1,007 | 1,010 | +1% |
   | Peak hand speed (m/s) | 23.5 | 25.9 | 27.3 | **+16%** |

   Always report hand speed with its cutoff.

## Architecture

```
figshare (raw C3D, MD5-checked) -> ingest (canonical markers, m, Z-up)
  -> QA (missing %, gaps, spikes, pelvis rigid-body: swap vs soft tissue, source codes)
  -> signal (gap fill <= 50 ms, 4th-order zero-lag Butterworth, Winter residual cutoff per system)
  -> events (throwing side, frame alignment, release, foot events; validated vs Vicon / force plates)
  -> metrics (time series: pelvis/trunk rotation, separation, angular velocities, hand speed; POI per trial)
  -> storage: Parquet (timeseries partitioned by source/subject) + DuckDB views + BigQuery loader
Orchestration: Airflow DAG (dags/). Runtime: Dockerfile. CI: GitHub Actions (tests, DAG parse, Docker build).
```

| Stage | Code |
|:--|:--|
| Download + manifest with checksums | `src/ep_mocap/download.py` |
| Ingest | `src/ep_mocap/ingest.py` |
| QA | `src/ep_mocap/qa.py` |
| Signal processing | `src/ep_mocap/signal.py` |
| Events | `src/ep_mocap/events.py` |
| Metrics | `src/ep_mocap/metrics.py` |
| Pipeline + validation | `src/ep_mocap/pipeline.py`, `src/ep_mocap/validate.py` |
| Warehouse | `sql/schema.sql` (DuckDB), `src/ep_mocap/load_bigquery.py` |
| Orchestration / runtime / CI | `dags/mocap_pipeline.py`, `Dockerfile`, `.github/workflows/ci.yml` |

**BigQuery design.** The time series are partitioned by an integer range on `source_id` and clustered by `trial_id`, so querying one trial scans one partition instead of the full table. Schemas are generated from the Parquet files, so the warehouse always matches the code.

**Loaded to a live BigQuery project (2026-12-26).** All three tables (`trials`, `qa_markers`, `timeseries`, 778,375 frames) loaded with `python -m ep_mocap.load_bigquery --project <id>`. A check query on `ep_mocap.trials` returned the same QA counts as the local run (Driveline 34 FAIL / 6 PASS / 62 WARN; Ozkaya 33 FAIL / 794 PASS / 73 WARN), and scanned 14 KB.

![BigQuery check query: QA counts by source](figures/bigquery_verification.png)

**Tests** (`tests/`, 15). Synthetic throws are written as real C3D files with known answers in both directions:
- units (m/mm) and vertical axis (Y-up/Z-up) are standardized;
- gap filling and filtering behave as expected;
- a label swap fails, a gap fails and a spike is counted, while smooth soft-tissue movement only warns;
- release and foot events are recovered for right- and left-handed throws;
- force-plate onset and unloading are detected;
- the release offset is learned out of sample.

```bash
pip install -r requirements.txt           # plus `unar` for the RAR archives
PYTHONPATH=src python -m ep_mocap.download
PYTHONPATH=src python -m ep_mocap.pipeline
PYTHONPATH=src python -m ep_mocap.validate
PYTHONPATH=src python -m ep_mocap.figure
PYTHONPATH=src python -m ep_mocap.load_bigquery --project YOUR_PROJECT --dry-run
python -m pytest tests -q
```

## Decisions made after seeing the data
- **Pelvis QA rule.** v1 failed any trial with pelvis-distance CV >5%, which flagged 87 of 102 Driveline throws. Inspection showed smooth soft-tissue movement, not swaps, so the rule now splits jumps (FAIL) from smooth CV (WARN). The synthetic tests cover both directions.
- **Foot-event validation.** v1 validated lead-foot contact against the force plates. In Ozkaya's task the lead foot never lifts, so the comparison was meaningless (median error 890 ms). It was replaced by rear-foot off, the event both sensors see.
- **Ball-release detector.** The ball marker is lost within a few frames of release, so v1's "10 cm separation" rule never triggered on time (25 ms median error). Release is now the onset of separation (> 1 cm): 5 ms.
- **Release offset.** The offset is learned on Ozkaya S1 and not applied to Driveline (different population).

## Limitations
- **BigQuery** was loaded and checked from a local run, not from the Airflow DAG; set `EP_GCP_PROJECT` in Airflow to run that step on schedule.
- **Docker** builds in CI. It was not built in the development environment.
- **Driveline cutoffs** from residual analysis reached the top of the search range (30 Hz). The sensitivity table shows which metrics this affects.
- **Marker-only metrics.** Pelvis and trunk rotation come from ASIS and shoulder lines, not a full segment model. That is enough for timing and peak velocities, and agrees with the published values within 1 SD.
- **Ozkaya: 2 of 7 subjects** were downloaded (960 files, ~2 GB). Add more subjects with `--ozkaya-subjects`.
- **Licenses:** Driveline C3D (Boddy 2018, figshare 6363518 / 6363569) are CC BY 4.0 as stated on figshare and in Marsh et al. 2018 (the figshare API returns no license field). Ozkaya et al. 2018 (collection 4017808) is CC0. Raw files are not committed.

## References
- Marsh JA, Wagshol MI, Boddy KJ, et al. (2018). Effects of a six-week weighted-implement throwing program on baseball pitching velocity, kinematics, arm stress, and arm range of motion. *PeerJ* 6:e6003. doi:10.7717/peerj.6003
- Ozkaya G, Jung HR, Jeong IS, et al. (2018). Three-dimensional motion capture data during repetitive overarm throwing practice. *Scientific Data* 5:180272. doi:10.1038/sdata.2018.272
- Winter DA (2009). *Biomechanics and Motor Control of Human Movement*, 4th ed. Wiley.

---

# Pipeline de captura de movimiento (ES)

**Titular: un solo pipeline ingiere C3D crudos de dos sistemas de captura distintos (OptiTrack a 240 Hz en metros y Vicon a 200 Hz en milímetros), revisa la calidad, filtra, detecta eventos y guarda las series de tiempo completas más las métricas resumen. Son 1,002 lanzamientos y 778,375 cuadros. La liberación detectada coincide con una referencia independiente con una mediana de 5 ms, y las métricas de los pitchers quedan a menos de una desviación estándar del estudio publicado con los mismos atletas.**

## Hallazgos
1. **Los dos sistemas difieren en casi todo lo que importa para un pipeline:** frecuencia, unidades, nombres de marcadores y eventos. Un mapa de marcadores por sistema deja todo lo demás igual para ambos.
2. **Los eventos de Vicon no significan lo que dicen sus nombres:** "Foot Strike", "Event" y "Foot Off" son en realidad inicio, liberación y fin. El pipeline los asigna por su orden en el tiempo.
3. **Calidad:**
   - Driveline: 6 PASS, 62 avisos y 34 fallas, sobre todo por marcadores de los dedos del pie faltantes.
   - Ozkaya: 794 PASS, 73 avisos y 33 fallas, sobre todo por marcadores ASIS faltantes.
4. **En los pitchers, los marcadores de la pelvis se mueven con la piel:** la distancia entre las ASIS varía 6.6% de forma suave. Los intercambios de etiquetas reales son saltos bruscos. La revisión ahora distingue los dos casos.
5. **En Ozkaya el pie de adelante nunca se despega:** el evento que ven los dos sensores es el despegue del pie de atrás, y con marcadores queda unos 30 ms tarde. Para eventos del pie, conviene usar plataformas de fuerza.
6. **Los novatos alcanzan la máxima velocidad de la mano 30 ms después de soltar la pelota.** Ese desfase no se traslada a los pitchers.
7. **La velocidad de la mano depende del filtro (+16%); las del tronco casi no (≤3%).**

## Arquitectura
- Descarga verificada con MD5.
- Ingesta, revisión de calidad, señales, eventos y métricas.
- Almacenamiento en Parquet, DuckDB y BigQuery (con particiones y clustering).
- Orquestación con Airflow: el DAG se ejecutó completo con éxito.
- Docker y GitHub Actions (pruebas, DAG y Docker).
- 15 pruebas con datos sintéticos de respuesta conocida.

## Limitaciones
- La carga a BigQuery ya se probó en un proyecto real (26 de diciembre de 2026): las tres tablas cargaron y la consulta de control dio los mismos conteos de calidad. Se corrió desde la computadora, no desde el DAG de Airflow.
- Docker se construye en el CI.
- De Ozkaya solo se usaron 2 de los 7 sujetos.

---
*Emerson Jimenez · Emerson Performance · https://ejimenezperformance.github.io*
