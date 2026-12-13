"""Persist forecasts and actual generation measurements in local SQLite."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from src.predictor import ROOT, forecast_provenance


DATABASE = ROOT / "data/processed/tokenlens.sqlite3"


def prediction_error(expected, actual):
    absolute = abs(expected - actual)
    return absolute, 100 * absolute / actual if actual else None


@contextmanager
def database(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path):
    with database(path) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                prompt_sha256 TEXT NOT NULL,
                rendered_sha256 TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                expected_output_tokens REAL NOT NULL,
                intervals_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY,
                forecast_id INTEGER NOT NULL REFERENCES forecasts(id),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                seconds REAL NOT NULL,
                stop_reason TEXT NOT NULL,
                comparable_input INTEGER NOT NULL,
                absolute_error REAL NOT NULL,
                percentage_error REAL,
                provider_json TEXT NOT NULL
            );
        """)


def save_forecast(forecast, path=DATABASE):
    initialize(path)
    provenance = {**forecast_provenance(forecast.model_label),
                  "castillo_model": forecast.model_label,
                  "forecast_sha256": forecast.model_sha256,
                  "calibration_sha256": forecast.calibration_sha256}
    with database(path) as connection:
        return connection.execute("""
            INSERT INTO forecasts
                (prompt_sha256, rendered_sha256, input_tokens, expected_output_tokens,
                 intervals_json, provenance_json)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            hashlib.sha256(forecast.prompt.encode()).hexdigest(),
            hashlib.sha256(forecast.rendered_prompt.encode()).hexdigest(),
            forecast.input_tokens, forecast.expected, json.dumps(forecast.intervals),
            json.dumps(provenance),
        )).lastrowid


def save_generation(forecast_id, generation, path=DATABASE):
    with database(path) as connection:
        row = connection.execute(
            "SELECT expected_output_tokens, input_tokens FROM forecasts WHERE id = ?", (forecast_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Generation must reference a stored forecast.")
        absolute, percent = prediction_error(row[0], generation.output_tokens)
        connection.execute("""
            INSERT INTO generations
                (forecast_id, input_tokens, output_tokens, seconds, stop_reason,
                 comparable_input, absolute_error, percentage_error, provider_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (forecast_id, generation.input_tokens, generation.output_tokens, generation.seconds,
              generation.stop_reason, int(generation.comparable_input), absolute, percent,
              json.dumps({**generation.provider, "input_token_delta": generation.input_tokens - row[1]})))
    return absolute, percent


def read_analytics(path=DATABASE):
    """Read summary metrics and the 100 most recent saved completions."""
    if not Path(path).is_file():
        return {"forecasts": 0, "generations": 0, "tokens": 0, "mae": None,
                "error_count": 0, "capped": 0, "capped_mae": None, "unknown": 0, "input_mismatches": 0}, []
    with database(path) as connection:
        connection.execute("BEGIN")
        forecasts, = connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()
        generations, tokens, mae, error_count, capped, capped_mae, unknown, mismatches = connection.execute("""
            SELECT COUNT(*), COALESCE(SUM(g.input_tokens + g.output_tokens), 0),
                   AVG(CASE WHEN g.comparable_input = 1 AND stop_reason IN ('stop', 'eos') THEN absolute_error END),
                   COUNT(CASE WHEN g.comparable_input = 1 AND stop_reason IN ('stop', 'eos') THEN 1 END),
                   COUNT(CASE WHEN stop_reason IN ('limit', 'cap_hit') THEN 1 END),
                   AVG(CASE WHEN stop_reason IN ('limit', 'cap_hit') THEN absolute_error END),
                   COUNT(CASE WHEN stop_reason NOT IN ('stop', 'eos', 'limit', 'cap_hit') THEN 1 END),
                   COUNT(CASE WHEN g.input_tokens <> f.input_tokens THEN 1 END)
            FROM generations g JOIN forecasts f ON f.id = g.forecast_id
        """).fetchone()
        history = connection.execute("""
            SELECT g.id, g.created_at, f.expected_output_tokens, g.output_tokens, g.comparable_input,
                   CASE WHEN g.stop_reason = 'limit'
                         AND json_extract(g.provider_json, '$.runtime') = 'Cloudflare Workers AI'
                         AND json_extract(g.provider_json, '$.provider_finish_reason') IS NULL
                        THEN 'cap_hit' ELSE g.stop_reason END,
                   g.input_tokens - f.input_tokens AS input_delta,
                   f.input_tokens, g.input_tokens,
                   json_extract(g.provider_json, '$.provider_finish_reason'),
                   json_extract(g.provider_json, '$.provider_finish_state')
            FROM generations AS g JOIN forecasts AS f ON f.id = g.forecast_id
            ORDER BY g.id DESC LIMIT 100
        """).fetchall()
    return {"forecasts": forecasts, "generations": generations, "tokens": tokens,
            "mae": mae, "error_count": error_count, "capped": capped, "capped_mae": capped_mae,
            "unknown": unknown, "input_mismatches": mismatches}, history[::-1]
