import json

# ==========================================
# NODE FORMAT
# ==========================================
# Every value is a node: {"name": ..., "format": ..., "unit": ..., "value": ...}
#
# format "record" -> value is a list of nodes (a package with fixed values)
# format "list"   -> value is a list of records, 0 to n entries, same shape each.
#                    A record is a list of nodes.
# any other format -> value is a plain value (number, text, list of numbers, None)
#
# value None always means "not calculated". An empty list [] means
# "calculated, nothing found".
#
# One observation = a list of top-level nodes.

# Camera values that change between observations stay in the data.
# All other camera values must be identical all day and go into the constants.
CAMERA_CHANGING = ["gain", "mean_brightness_gray", "clipped"]


def make_node(name, fmt, unit, value):
    return {"name": name, "format": fmt, "unit": unit, "value": value}


# ==========================================
# 0. BUILD THE NODE LIST OF ONE OBSERVATION
# ==========================================

def build_observation_nodes(raw):
    # Split camera settings: changing ones stay as nodes, fixed ones become constants.
    changing = []
    camera_constants = {}

    for node in raw["camera_settings"]:
        if node["name"] in CAMERA_CHANGING:
            changing.append(node)
        else:
            camera_constants[node["name"]] = node["value"]

    # image_path is left out on purpose: a file path means nothing to the agent.
    nodes = [
        make_node("observation_id", "count", None, raw["observation_id"]),
        raw["timestamp"],
        make_node("camera_settings", "record", None, changing)
    ] + raw["analysis"]

    return nodes, camera_constants


def validate_node(node, path=""):
    # Checks that the format label matches what the value really contains.
    # Without this, a wrong label ends in a confusing Python error later.
    here = f"{path}/{node['name']}"
    value = node["value"]

    if value is None:
        return

    if node["format"] == "record":
        if not (isinstance(value, list) and all(isinstance(c, dict) for c in value)):
            raise ValueError(f"{here}: labeled 'record' but the value is not a list of nodes")
        for child in value:
            validate_node(child, here)

    elif node["format"] == "list":
        is_list_of_records = isinstance(value, list) and all(
            isinstance(record, list) and all(isinstance(c, dict) for c in record)
            for record in value
        )
        if not is_list_of_records:
            raise ValueError(f"{here}: labeled 'list' but the value is not a list of records (a record = list of nodes)")
        for record in value:
            for child in record:
                validate_node(child, here)


# ==========================================
# 1. ENCODE: nodes -> plain numbers
# ==========================================

def encode_node(node):
    # Not calculated: stays null, whatever the format is.
    if node["value"] is None:
        return None

    # record: a package of nodes -> list of their values, same order.
    if node["format"] == "record":
        return [encode_node(child) for child in node["value"]]

    # list: any number of records (may be empty) -> one inner list per record.
    if node["format"] == "list":
        return [[encode_node(child) for child in record] for record in node["value"]]

    # Everything else is already a plain value.
    return node["value"]


def encode_observation(nodes):
    return [encode_node(node) for node in nodes]


# ==========================================
# 2. DAILY SCHEMA: shapes collected from all observations of the day
# ==========================================

def shape_of(node):
    # A shape is a node without its value: name, format, unit (and children).
    shape = {"name": node["name"], "format": node["format"], "unit": node["unit"]}
    value = node["value"]

    # None or an empty list tells nothing about the inner shape. Unknown for now.
    if node["format"] == "record":
        shape["fields"] = [shape_of(child) for child in value] if value else None

    elif node["format"] == "list":
        shape["item"] = [shape_of(child) for child in value[0]] if value else None

    return shape


def merge_children(a_children, b_children, name):
    # Two child lists of the same node must have the same length and shapes.
    if len(a_children) != len(b_children):
        raise ValueError(f"Different number of values inside '{name}'")
    return [merge_shape(x, y) for x, y in zip(a_children, b_children)]


def merge_shape(a, b):
    # Two shapes of the same node (from two observations) must be identical.
    if (a["name"], a["format"], a["unit"]) != (b["name"], b["format"], b["unit"]):
        raise ValueError(f"Schema mismatch: '{a['name']}' vs '{b['name']}'")

    merged = dict(a)
    key = "fields" if a["format"] == "record" else "item"

    if a["format"] in ("record", "list"):
        if a[key] is None:
            merged[key] = b[key]
        elif b[key] is not None:
            merged[key] = merge_children(a[key], b[key], a["name"])

    return merged


def build_daily_shapes(all_observations):
    shapes = None

    for nodes in all_observations:
        current = [shape_of(node) for node in nodes]

        if shapes is None:
            shapes = current
        else:
            shapes = merge_children(shapes, current, "observation")

    return shapes


def check_constants(all_constants):
    # If one observation was made with other constants, the numbers
    # of that day would be described wrongly. Stop in that case.
    first = all_constants[0]

    for number, constants in enumerate(all_constants):
        if constants != first:
            raise ValueError(f"Constants of observation #{number} differ from the first one")

    return first


# ==========================================
# 3. SCHEMA TEXT for the agent (order of lines = order of numbers)
# ==========================================

def describe_shape(shape, descriptions, missing, depth=0):
    pad = "  " * depth
    unit = f" [{shape['unit']}]" if shape["unit"] else ""

    # Descriptions are written by hand, once per name. Collect missing ones.
    text = descriptions.get(shape["name"])
    if text is None:
        missing.append(shape["name"])
        text = "???"

    lines = [f"{pad}{shape['name']} ({shape['format']}){unit}: {text}"]

    if shape["format"] == "record":
        if shape["fields"] is None:
            lines.append(f"{pad}  (never calculated on this day)")
        else:
            for child in shape["fields"]:
                lines += describe_shape(child, descriptions, missing, depth + 1)

    elif shape["format"] == "list":
        if shape["item"] is None:
            lines.append(f"{pad}  (empty or not calculated in every observation of this day)")
        else:
            lines.append(f"{pad}  each entry contains, in this order:")
            for child in shape["item"]:
                lines += describe_shape(child, descriptions, missing, depth + 2)

    return lines


def build_schema_text(shapes, constants, descriptions):
    missing = []
    lines = ["CONSTANTS", json.dumps(constants), "", "ORDER OF VALUES IN EVERY OBSERVATION"]

    for shape in shapes:
        lines += describe_shape(shape, descriptions, missing)

    # Stop if a name has no description yet, so nothing is forgotten.
    if missing:
        raise ValueError(f"Missing descriptions for: {sorted(set(missing))}")

    return "\n".join(lines)


# ==========================================
# 4. DECODE + ROUND-TRIP TEST
# ==========================================

def decode_node(shape, values):
    # Rebuild a node from its shape and the plain numbers.
    node = {"name": shape["name"], "format": shape["format"], "unit": shape["unit"]}

    if values is None:
        node["value"] = None

    elif shape["format"] == "record":
        node["value"] = [decode_node(s, v) for s, v in zip(shape["fields"], values)]

    elif shape["format"] == "list":
        node["value"] = [
            [decode_node(s, v) for s, v in zip(shape["item"], record)]
            for record in values
        ]

    else:
        node["value"] = values

    return node


def round_trip_test(all_observations, shapes):
    # encode -> JSON text -> decode must give back exactly the original nodes.
    for number, nodes in enumerate(all_observations):
        encoded = json.loads(json.dumps(encode_observation(nodes)))
        decoded = [decode_node(s, v) for s, v in zip(shapes, encoded)]

        if decoded != nodes:
            raise ValueError(f"Round trip failed for observation #{number}")

    print(f"[ENCODER] Round trip OK for {len(all_observations)} observations.")


# ==========================================
# 5. EVERYTHING FOR ONE DAY
# ==========================================

def build_agent_package(raw_observations, descriptions, config_constants=None):
    # raw_observations: the saved observations of one day, as loaded from the database.
    # config_constants: thresholds from your config (grid, cell size, ...), as a dict.
    all_nodes = []
    all_constants = []

    for raw in raw_observations:
        nodes, camera_constants = build_observation_nodes(raw)

        for node in nodes:
            validate_node(node)

        all_nodes.append(nodes)
        all_constants.append(camera_constants)

    constants = check_constants(all_constants)
    constants.update(config_constants or {})

    shapes = build_daily_shapes(all_nodes)
    schema_text = build_schema_text(shapes, constants, descriptions)
    round_trip_test(all_nodes, shapes)

    return {
        "schema_text": schema_text,
        "observations": [encode_observation(nodes) for nodes in all_nodes]
    }