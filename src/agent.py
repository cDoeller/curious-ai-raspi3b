from database import (get_daily_schema,
                      save_daily_schema,
                      save_agent_observation,
                      )

# =========================
# DAILY SCHEMA 
# =========================
# Erzeugt die Definition für einen Tag. Darin stehen:
# - Struktur und Reihenfolge aller Arrays
# - Einheiten und Wertebereiche
# - Spatial Grid und Feldreihenfolge
# - Kamera-Grunddaten
# - Alle Analyse-Thresholds
# - Definitionen für Clipping, Motion, Objects und Changes
# - Schema-Version
def create_daily_schema(raw_data):
    return

# =========================
# TRANSFORM OBS DATA 
# =========================
# Erzeugt aus einer vollständigen Original-Observation die kompakte Agent-Repräsentation:
# - Redundante Keys entfernen
# - Arrays mit festgelegter Reihenfolge erzeugen
# - row und col entfernen
# - class_id durch label ersetzen
# - Bounding Boxes vereinheitlichen
# - Changes integrieren
# - Messwerte und Präzision erhalten
def transform_observation(raw_data):
    return

# =========================
# HANDLE AGENT DATA INPUT
# =========================
def handle_agent_data_input(raw_data):
    # Get existing daily schema.
    daily_schema = get_daily_schema(date)

    # Create schema if it does not exist yet.
    if daily_schema is None:
        daily_schema = create_daily_schema(raw_data)

        schema_id = save_daily_schema(date, daily_schema)
    else:
        schema_id = daily_schema["id"]

    # Transform current observation.
    agent_observation = transform_observation(raw_data)

    # Save transformed observation.
    save_agent_observation(
        observation_id,
        schema_id,
        agent_observation
    )

