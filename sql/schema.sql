-- Local warehouse (DuckDB) over the pipeline's Parquet output.
-- Same tables are loaded to BigQuery by src/ep_mocap/load_bigquery.py.
-- Run: duckdb data/processed/mocap.duckdb < sql/schema.sql

-- One row per trial: source metadata, QA verdict, events, point-of-interest metrics.
CREATE OR REPLACE VIEW trials AS
SELECT * FROM read_parquet('data/processed/trials.parquet');

-- One row per trial x required marker: missing %, longest gap, spikes.
CREATE OR REPLACE VIEW qa_markers AS
SELECT * FROM read_parquet('data/processed/qa_markers.parquet');

-- One row per frame: filtered canonical markers (m, Z-up, +X = throw direction,
-- right-handed convention) and derived signals. Partitioned by source/subject.
CREATE OR REPLACE VIEW timeseries AS
SELECT * FROM read_parquet('data/processed/timeseries/*/*/*.parquet', hive_partitioning = true);

-- QA summary by capture system
CREATE OR REPLACE VIEW qa_by_source AS
SELECT source, system, qa_status, count(*) AS trials
FROM trials GROUP BY ALL ORDER BY source, qa_status;

-- Markers that cause failures most often
CREATE OR REPLACE VIEW worst_markers AS
SELECT t.source, m.marker,
       round(avg(m.missing_pct), 2) AS avg_missing_pct,
       round(max(m.longest_gap_ms), 0) AS max_gap_ms,
       sum(m.spikes) AS spikes
FROM qa_markers m JOIN trials t USING (trial_id)
GROUP BY ALL ORDER BY avg_missing_pct DESC;

-- POI metrics ready for analysis (usable trials only)
CREATE OR REPLACE VIEW poi AS
SELECT trial_id, source, subject, phase, throw_side, ball_speed_mph, window_start_event,
       peak_pelvis_av_dps, peak_trunk_av_dps, peak_sep_deg, sep_at_window_start_deg,
       pelvis_peak_ms_before_br, trunk_peak_ms_before_br, pelvis_before_trunk,
       peak_hand_speed_mps, window_to_br_ms
FROM trials WHERE qa_status <> 'FAIL' AND poi_status = 'ok';
