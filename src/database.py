
import sqlite3
import json

from pathlib import Path
from datetime import datetime
from filesystem import get_now_timestamp

# Database path
# The path is relative to the project root, not the current terminal directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "curious_ai.db"


def get_connection():
    # Check that the database already exists.
    # sqlite3.connect() would otherwise silently create a new database.
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    # Return database rows as dictionaries-like objects.
    conn.row_factory = sqlite3.Row

    # Enable foreign key constraints
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def init_db():
    """Create the observations table if it does not exist."""

    conn = get_connection()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (

                observation_id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp TEXT NOT NULL,
                image_path TEXT,

                camera_settings TEXT,
                analysis TEXT
            )
        """)

        # An index makes chronological queries faster.
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_observations_timestamp
            ON observations(timestamp)
        """)

        conn.commit()

    finally:
        conn.close()

    print(f"Database initialized: {DB_PATH}")


def save_observation(
    image_path=None,
    timestamp=None,
    camera_settings=None,
    analysis=None,
):
    """Save one observation and return its ID."""

    # Convert Python dictionaries into JSON strings for SQLite.
    camera_json = json.dumps(camera_settings) if camera_settings is not None else None
    analysis_json = json.dumps(analysis) if analysis is not None else None
    image_path_json = json.dumps(image_path) if image_path is not None else None
    timestamp_json = json.dumps(timestamp) if timestamp is not None else None

    conn = get_connection()

    try:
        cursor = conn.execute("""
            INSERT INTO observations (
                timestamp,
                image_path,
                camera_settings,
                analysis
            )
            VALUES (?, ?, ?, ?)
        """, (
            timestamp_json,
            image_path_json,
            camera_json,
            analysis_json
        ))

        conn.commit()

        # SQLite generates the ID automatically.
        observation_id = cursor.lastrowid

    finally:
        print (f"\n[DATABASE] observation {observation_id} saved in DB.")
        conn.close()

    # Retrieve the complete saved observation.
    observation = get_observation(observation_id)
    
    # print ("\nsaved observation: ", observation)

    return observation


def get_observation(observation_id):
    """Retrieve one observation by its ID."""

    conn = get_connection()

    try:
        row = conn.execute("""
            SELECT *
            FROM observations
            WHERE observation_id = ?
        """, (observation_id,)).fetchone()

    finally:
        conn.close()

    if row is None:
        return None

    observation = dict(row)

    # Convert all JSON strings back into Python objects.
    for key in (
        "timestamp",
        "image_path",
        "camera_settings",
        "analysis"
    ):
        if observation[key] is not None:
            observation[key] = json.loads(observation[key])

    return observation


def get_previous_image_path():
    conn = get_connection()

    try:
        row = conn.execute("""
            SELECT image_path
            FROM observations
            WHERE image_path IS NOT NULL
            ORDER BY observation_id DESC
            LIMIT 1
        """).fetchone()

    finally:
        conn.close()

    if row is None:
        return None

    return json.loads(row["image_path"])


def get_node_value(nodes, name):
    """Retrieve the value of a named node."""

    return next(
        (node["value"] for node in nodes if node["name"] == name),
        None
    )

# timestamp = observation["timestamp"]["value"]
# image_path = observation["image_path"]["value"]



def get_daily_observations():
    """Retrieve all observations from the current day."""

    today = get_now_timestamp()[:10]

    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT *
            FROM observations
            WHERE json_extract(timestamp, '$.value') LIKE ?
            ORDER BY observation_id ASC
        """, (f"{today}%",)).fetchall()

    finally:
        conn.close()

    observations = []

    for row in rows:

        observation = dict(row)

        # Convert all JSON strings back into Python objects.
        for key in (
            "timestamp",
            "image_path",
            "camera_settings",
            "analysis"
        ):
            if observation[key] is not None:
                observation[key] = json.loads(observation[key])

        observations.append(observation)

    return observations



if __name__ == "__main__":
    init_db()
