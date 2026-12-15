from ollama import AsyncClient, chat, embeddings as ollama_embeddings
from typology.constant import space_classification
from typing import Optional, List, Tuple, Dict
import json
import math
import random

from typology.data_structure import fp_graph_to_pydantic, schema_for_ollama_strings
from typology.data_structure import ZoneBase, AccessBase, FloorplanGraphBase
from typology.constant import ZoneType, AccessType

from typology.data_structure import pydantic_to_llm_tables

# -------------------------
# Embedding helpers & cache
# -------------------------

# Choose an embedding model you have locally. Common choices:
# - "nomic-embed-text"
# - "mxbai-embed-large"
EMBED_MODEL = "nomic-embed-text"

# Cache: list of tuples (superclass, phrase_lower, vector_list[float])
_SPACE_EMBED_INDEX: Optional[List[Tuple[str, str, List[float]]]] = None
# Also keep a phrase->superclass direct lookup for fast exact/normalized matches
_PHRASE_TO_SUPER: Dict[str, str] = {}

# Cache for access type embeddings: (access_label_lower, vector)
_ACCESS_EMBED_INDEX: Optional[List[Tuple[str, List[float]]]] = None

def _get_embedding(text: str, model: str = EMBED_MODEL) -> Optional[List[float]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        res = ollama_embeddings(model=model, prompt=text)
        # Ollama returns {"embedding": [floats], ...}
        return res.get("embedding")
    except Exception:
        print("FAAAIIILEEDD")
        return None

def _cosine_sim(a: List[float], b: List[float]) -> float:
    # Robust cosine similarity without numpy
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na  += x * x
        nb  += y * y
    if na == 0.0 or nb == 0.0:
        return -1.0
    return dot / (math.sqrt(na) * math.sqrt(nb))

def _normalize_phrase(s: str) -> str:
    return " ".join(s.lower().strip().split())

def _build_space_embed_index(model: str = EMBED_MODEL) -> List[Tuple[str, str, List[float]]]:
    global _PHRASE_TO_SUPER
    index: List[Tuple[str, str, List[float]]] = []
    _PHRASE_TO_SUPER = {}
    for superclass, phrases in space_classification.items():
        for p in phrases:
            p_norm = _normalize_phrase(p)
            vec = _get_embedding(p_norm, model=model)
            # Skip phrases we fail to embed
            if vec is None:
                continue
            index.append((superclass, p_norm, vec))
            _PHRASE_TO_SUPER[p_norm] = superclass
    return index

def _get_space_embed_index(model: str = EMBED_MODEL) -> List[Tuple[str, str, List[float]]]:
    global _SPACE_EMBED_INDEX
    if _SPACE_EMBED_INDEX is None:
        _SPACE_EMBED_INDEX = _build_space_embed_index(model=model)
    return _SPACE_EMBED_INDEX

def _superclass_from_phrase_or_similar(text: str, model: str = EMBED_MODEL) -> Optional[str]:
    """
    Try direct mapping from phrase → superclass; otherwise use embedding similarity
    against precomputed classification phrases to pick the closest superclass.
    """
    if not text:
        return None
    t_norm = _normalize_phrase(text)

    # 1) Direct hit on a known phrase in the classification table
    if t_norm in _PHRASE_TO_SUPER:
        return _PHRASE_TO_SUPER[t_norm]

    # 2) Semantic match via embeddings
    vec = _get_embedding(t_norm, model=model)
    if vec is None:
        return None

    index = _get_space_embed_index(model=model)
    best_super = None
    best_sim = -2.0  # lower than worst possible cosine
    for superclass, phrase_norm, phrase_vec in index:
        sim = _cosine_sim(vec, phrase_vec)
        if sim > best_sim:
            best_sim = sim
            best_super = superclass
    return best_super


def _build_access_embed_index(model: str = EMBED_MODEL) -> List[Tuple[str, List[float]]]:
    """
    Build embeddings for each access type label found in AccessType (excluding UNDEFINED).
    We match directly to these labels during fallback.
    """
    index: List[Tuple[str, List[float]]] = []
    # Use the enum names themselves (e.g., "DIRECT", "RESTRICTED", ...).
    for a in AccessType:
        if a == AccessType.UNDEFINED:
            continue
        label_norm = _normalize_phrase(a.name)
        vec = _get_embedding(label_norm, model=model)
        if vec is None:
            continue
        index.append((label_norm, vec))
    return index

def _get_access_embed_index(model: str = EMBED_MODEL) -> List[Tuple[str, List[float]]]:
    global _ACCESS_EMBED_INDEX
    if _ACCESS_EMBED_INDEX is None:
        _ACCESS_EMBED_INDEX = _build_access_embed_index(model=model)
    return _ACCESS_EMBED_INDEX


def _get_closest_access_type(text: str, model: str = EMBED_MODEL) -> Optional[str]:
    """
    Given arbitrary text, return the closest AccessType label (by name) via cosine similarity.
    """
    t_norm = _normalize_phrase(text)
    if not t_norm:
        return None

    # Exact name hit first (cheap win)
    for a in AccessType:
        if a == AccessType.UNDEFINED:
            continue
        if _normalize_phrase(a.name) == t_norm:
            return a.name

    # Semantic match
    vec = _get_embedding(t_norm, model=model)
    if vec is None:
        return None

    index = _get_access_embed_index(model=model)
    best_label = None
    best_sim = -2.0
    for label_norm, label_vec in index:
        sim = _cosine_sim(vec, label_vec)
        if sim > best_sim:
            best_sim = sim
            best_label = label_norm

    return best_label.upper() if best_label else None

# -------------------------
# Main prediction function
# -------------------------

def predict_zone(G_fp, node, prompt, seed, model='gemma3:270m', temp=0.0, think=False):
    print(f'predicting zone node {node}')
    space_classification_json = json.dumps(space_classification)

    # ZoneType enum likely contains superclasses like WORK, MEETING, ...
    zone_list = [r.name for r in ZoneType if r != ZoneType.UNDEFINED]

    # Precompute (lazy) the classification embedding index once (safe to call repeatedly)
    _get_space_embed_index(model=EMBED_MODEL)

    # convert graph to pydantic scheme
    fp_graph = fp_graph_to_pydantic(G_fp)
    node_table, coo = pydantic_to_llm_tables(fp_graph)
    entrance_list = fp_graph.stats.entrances

    # create base node
    raw_schema = ZoneBase.model_json_schema()
    zone_schema = schema_for_ollama_strings(raw_schema)

    SYSTEM_PROMPT = f"""You are an architect assigning zone type for a node in a floor plan graph.
    Step:
    1) Read the input floor plan graph below:
    {node_table}
    {coo}
    entrance node : {entrance_list}

    2) Consider the following rules and configurations:
    {prompt}

    3) Consider the following detailed zone classification:
    {space_classification_json}

    4) Zone list to select: {zone_list}

    5) Predict the zone based on the given requirements, connectivity and node spatial properties, such as area, total perimeter, total perimeter of windows, walls, doors, partitions, and perimeter.

    6) Output only one word from the zone list
    """


    USER_PROMPT = f"""Assign zone of the node {node}"""


    
    response = chat(
        model=model,
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_PROMPT}],
        think=think,
        format=zone_schema,
        options={
            'seed': seed,
            # 'num_predict': 500,
            'temperature': temp
        }
    )

    print('---start message')
    print(response.message.content)
    print('---end message')
    
    try:
        zone_predict = ZoneBase.model_validate_json(response.message.content)
    except:
        print("missed prediction")
        candidate_text = response.message.content.strip().upper()  # could be something like "boardroom" or junk
        # Try semantic mapping -> superclass name (e.g., "MEETING")
        print(candidate_text)
        mapped_super = _superclass_from_phrase_or_similar(candidate_text, model=EMBED_MODEL)
        if mapped_super and mapped_super in zone_list:
            chosen_zone = mapped_super
            print(f"closes zone = {chosen_zone}")
        else:
            # Last-resort fallback to random to preserve behavior in worst case
            print("embedding failed; randomly chosen")
            chosen_zone = random.choice(zone_list)
        zone_predict = ZoneBase(zone=chosen_zone)
        
    return zone_predict


def predict_access(G_fp, node_u, node_v, prompt, seed, model='gemma3:270m', temp=0.0, think=False):
    print(f'predicting access node {node_u}-{node_v}')
    access_list = [r.name for r in AccessType if r != AccessType.UNDEFINED]

    # Precompute (lazy) the classification embedding index once (safe to call repeatedly)
    _get_access_embed_index(model=EMBED_MODEL)

    # convert graph to pydantic scheme
    fp_graph = fp_graph_to_pydantic(G_fp)
    node_table, coo = pydantic_to_llm_tables(fp_graph)
    entrance_list = fp_graph.stats.entrances

    # create base node
    raw_schema = AccessBase.model_json_schema()
    access_schema = schema_for_ollama_strings(raw_schema)

    SYSTEM_PROMPT = f"""You are an architect assigning connectivity between two space in the given floor plan graph.
    Step:
    1) Read the input floor plan graph below:
    {node_table}
    {coo}
    entrance node : {entrance_list}

    2) Consider the following rules and configurations:
    {prompt}
    
    3) Connectivity list to select: {access_list}

    4) Predict the access based on the given requirements, connectivity and node zonetype.

    5) Output only one word from the access list
    """


    USER_PROMPT = f"""Assign connectivity between the node {node_u} and node {node_v}"""

 
    
    response = chat(
        model=model,
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_PROMPT}],
        think=think,
        format=access_schema,
        options={
            'seed': seed,
            # 'num_predict': 500,
            'temperature': temp
        }
    )
    print('---start message')
    print(response.message.content)
    print('---end message')
    
    try:
        access_predict = AccessBase.model_validate_json(response.message.content)
    except:
        print("missed prediction")
        candidate_text = response.message.content.strip().upper()  # could be something like "boardroom" or junk
        # Try semantic mapping -> superclass name (e.g., "MEETING")
        print(candidate_text)
        closest_type = _get_closest_access_type(candidate_text, model=EMBED_MODEL)
        if closest_type and closest_type in access_list:
            chosen_access= closest_type
            print(f"closest zone = {chosen_access}")
        else:
            # Last-resort fallback to random to preserve behavior in worst case
            print("embedding failed; randomly chosen")
            chosen_access = random.choice(access_list)
        access_predict = ZoneBase(zone=chosen_access)
        
    return access_predict


def predict_graph(G_fp, prompt, seed, model='gemma3:270m', temp=0.0, think=False, system_prompt=None, num_gpu=None, num_ctx=None):
    # convert graph to pydantic scheme
    fp_graph = fp_graph_to_pydantic(G_fp)
    node_table, coo = pydantic_to_llm_tables(fp_graph)
    entrance_list = fp_graph.stats.entrances

    space_classification_json = json.dumps(space_classification)


    # basemodel
    raw_schema = FloorplanGraphBase.model_json_schema()
    floorplan_schema = schema_for_ollama_strings(raw_schema)

    

    SYSTEM_PROMPT = f"""
    You are an architect-planner. Your job is to COMPLETE missing attributes in an office floor plan *graph* while keeping the graph structure identical.

    ## Inputs
    - You receive a **FloorplanGraph** JSON (nodes + edges) with some fields set to "UNDEFINED".
    - You also receive:
    - **Area targeting** describing the desired total area per zone types in square meters and percentage total floor area.
    - **Space classification catalog** (JSON) describing valid zone types, access types, and their intended adjacencies/usage.

    ## Task
    - For every node/edge attribute that is "UNDEFINED", assign a **valid** value.
    - Do **not** change existing non-UNDEFINED values.
    - Do **not** add, delete, or rename nodes or edges; do not change IDs.
    - Ensure assignments are **functional and logical** for the intended office type.

    ## Hard Constraints (must follow)
    1) **No topology edits**: The node/edge set and all IDs remain exactly as in the input. Only fill UNDEFINED attributes.
    2) **Valid values only**: Use only categories/labels defined in the space classification data.
    3) **Entrance logic**: Treat the following node IDs as entrances and ensure reasonable access/connectivity aligns with them:
    {list(entrance_list)}
    4) **Consistency**: Zone type, access type, and edge connectivity semantics must not contradict the classification catalog.
    5) **Determinism**: If multiple options are equally valid, choose the one most consistent with the design rules and typical adjacency patterns in the catalog (e.g., circulation connects to many, high-privacy adjacent to few).
    6) **No new keys**: Do not invent fields that are not in the schema.

    ## Area targeting
    {prompt}

    ## Space Classification Catalog (authoritative)
    {space_classification_json}

    ## Output Requirements
    - **Return only** a single JSON object that exactly matches the provided `format` schema (FloorplanGraphBase).
    - All former "UNDEFINED" fields must be resolved to valid values from the catalog.
    - Do not include any commentary, explanations, or extra keys outside the schema.

    ## Validation Checklist (before you answer)
    - [ ] Node/edge counts and IDs identical to input.
    - [ ] All previously UNDEFINED attributes are now valid per catalog.
    - [ ] Entrances support plausible access and circulation.
    - [ ] Area targeting are respected.
    - [ ] JSON conforms 100% to the schema.
    """

    input_json = fp_graph.model_dump_json()

    messages = []
    if system_prompt is not None:
        messages.append({'role': 'system', 'content': system_prompt})
    messages.append({'role': 'system', 'content': SYSTEM_PROMPT})
    messages.append({'role': 'user', 'content': input_json})

    options={
            'seed' : seed,
            # 'num_predict' : 1000,
            'temperature': temp}
    
    if num_ctx is not None:
        options['num_ctx'] = num_ctx
    if num_gpu is not None:
        options['num_gpu'] = num_gpu
    
    response = chat(
        model=model,
        messages=messages,
        format=floorplan_schema,  # Use Pydantic to generate the schema or format=schema
        think = think,
        options=options,
        )
    

    try:
        fp_graph_out = FloorplanGraphBase.model_validate_json(response.message.content)
        return fp_graph_out
    except:
        return None


async def predict_graph_async(G_fp, prompt, seed, model='gemma3:270m', temp=0.0, think=False, system_prompt=None, num_gpu=None, num_ctx=None, client: Optional[AsyncClient] = None, base_url: Optional[str] = None):
    """
    Async variant of predict_graph; lets callers run multiple Ollama requests concurrently.
    """
    fp_graph = fp_graph_to_pydantic(G_fp)
    node_table, coo = pydantic_to_llm_tables(fp_graph)
    entrance_list = fp_graph.stats.entrances

    space_classification_json = json.dumps(space_classification)

    raw_schema = FloorplanGraphBase.model_json_schema()
    floorplan_schema = schema_for_ollama_strings(raw_schema)

    SYSTEM_PROMPT = f"""
    You are an architect-planner. Your job is to COMPLETE missing attributes in an office floor plan *graph* while keeping the graph structure identical.

    ## Inputs
    - You receive a **FloorplanGraph** JSON (nodes + edges) with some fields set to "UNDEFINED".
    - You also receive:
    - **Area targeting** describing the desired total area per zone types in square meters and percentage total floor area.
    - **Space classification catalog** (JSON) describing valid zone types, access types, and their intended adjacencies/usage.

    ## Task
    - For every node/edge attribute that is "UNDEFINED", assign a **valid** value.
    - Do **not** change existing non-UNDEFINED values.
    - Do **not** add, delete, or rename nodes or edges; do not change IDs.
    - Ensure assignments are **functional and logical** for the intended office type.

    ## Hard Constraints (must follow)
    1) **No topology edits**: The node/edge set and all IDs remain exactly as in the input. Only fill UNDEFINED attributes.
    2) **Valid values only**: Use only categories/labels defined in the space classification data.
    3) **Entrance logic**: Treat the following node IDs as entrances and ensure reasonable access/connectivity aligns with them:
    {list(entrance_list)}
    4) **Consistency**: Zone type, access type, and edge connectivity semantics must not contradict the classification catalog.
    5) **Determinism**: If multiple options are equally valid, choose the one most consistent with the design rules and typical adjacency patterns in the catalog (e.g., circulation connects to many, high-privacy adjacent to few).
    6) **No new keys**: Do not invent fields that are not in the schema.

    ## Area targeting
    {prompt}

    ## Space Classification Catalog (authoritative)
    {space_classification_json}

    ## Output Requirements
    - **Return only** a single JSON object that exactly matches the provided `format` schema (FloorplanGraphBase).
    - All former "UNDEFINED" fields must be resolved to valid values from the catalog.
    - Do not include any commentary, explanations, or extra keys outside the schema.

    ## Validation Checklist (before you answer)
    - [ ] Node/edge counts and IDs identical to input.
    - [ ] All previously UNDEFINED attributes are now valid per catalog.
    - [ ] Entrances support plausible access and circulation.
    - [ ] Area targeting are respected.
    - [ ] JSON conforms 100% to the schema.
    """

    input_json = fp_graph.model_dump_json()

    messages = []
    if system_prompt is not None:
        messages.append({'role': 'system', 'content': system_prompt})
    messages.append({'role': 'system', 'content': SYSTEM_PROMPT})
    messages.append({'role': 'user', 'content': input_json})

    options = {
        'seed': seed,
        # 'num_predict': 1000,
        'temperature': temp
    }

    if num_gpu is not None:
        options['num_gpu'] = num_gpu
    if num_ctx is not None:
        options['num_ctx'] = num_ctx

    # async_client = client or AsyncClient(base_url=base_url)

    if client is not None:
        async_client = client
    elif base_url is not None:
        async_client = AsyncClient(host=base_url)
    else:
        async_client = AsyncClient()

    try:
        response = await async_client.chat(
            model=model,
            messages=messages,
            format=floorplan_schema,  # Use Pydantic to generate the schema or format=schema
            think=think,
            options=options,
        )
    except Exception:
        return None

    try:
        fp_graph_out = FloorplanGraphBase.model_validate_json(response.message.content)
        return fp_graph_out
    except Exception:
        return None
    

# using node table
def predict_graph2(G_fp, prompt, seed, model='gemma3:270m', temp=0.0, think=False):
    # convert graph to pydantic scheme
    fp_graph = fp_graph_to_pydantic(G_fp)
    node_table, coo = pydantic_to_llm_tables(fp_graph)
    entrance_list = fp_graph.stats.entrances

    space_classification_json = json.dumps(space_classification)


    # basemodel
    raw_schema = FloorplanGraphBase.model_json_schema()
    floorplan_schema = schema_for_ollama_strings(raw_schema)


    SYSTEM_PROMPT = f"""
    You are an architect–planner. Your job is to COMPLETE ONLY missing attributes in an office floor plan *graph* while keeping the graph structure identical.

    You will be given:
    - A **NODE TABLE** describing spaces (one row per node).
    - A **COO EDGE LIST** describing undirected edges (one row per edge).
    - A list of **ENTRANCE NODE IDS**.
    - Design **rules & configurations** (below).
    - A **space classification catalog** (JSON) that defines the valid zone/access categories and typical adjacencies.

    Your task:
    - Fill every attribute that is "UNDEFINED" with a valid value from the catalog.
    - Do **not** change any non-UNDEFINED value.
    - Do **not** add, delete, rename, or re-ID nodes/edges.
    - Ensure assignments are functional and logical for the intended office type.

    HARD CONSTRAINTS
    1) **Topology is immutable**: Node set, edge set, and all IDs must remain exactly as in the input tables.
    2) **Catalog-only values**: Use only categories that appear in the space classification catalog.
    3) **Entrances**: Treat the listed node IDs as entrances; ensure access/circulation is plausible with them.
    4) **No new fields**: Use only fields present in the FloorplanGraphBase schema. Do not invent keys.
    5) **Determinism**: If multiple valid choices exist, choose the one most consistent with the rules & catalog adjacency norms.

    DESIGN RULES & CONFIGURATIONS (apply carefully)
    {prompt}

    SPACE CLASSIFICATION CATALOG (authoritative; JSON)
    {space_classification_json}

    INPUT TABLE SCHEMAS (read carefully)
    - NODE TABLE (tab-separated; header present):
    id\tzone\taccess\t(area?)\t(degree?)\t(...)
    • id: string or int (stable node identifier)
    • zone, access: may be "UNDEFINED" and must be resolved to valid catalog values.
    • Other columns (if present) are informational; NEVER change their values except if explicitly "UNDEFINED".
    - COO EDGE LIST (tab-separated; header present):
    src\tdst
    • Undirected adjacency between nodes with given IDs. No self-loops unless shown.

    OUTPUT REQUIREMENTS
    - **Return only** a single JSON object that exactly conforms to the provided `format` (FloorplanGraphBase).
    - The JSON must reconstruct the same nodes/edges (same IDs) from the tables, with all previously "UNDEFINED" attributes now valid.
    - No explanations, no extra text, no extra keys—**JSON only**.

    VALIDATION CHECKLIST (before answering)
    - [ ] Node/edge counts and IDs identical to input tables.
    - [ ] All "UNDEFINED" attributes resolved using the catalog.
    - [ ] Entrance handling is plausible for access/circulation.
    - [ ] No keys beyond the FloorplanGraphBase schema.
    - [ ] JSON passes schema validation.
    """

    input_fp = (
    "BEGIN_NODE_TABLE_TSV\n"
    + str(node_table).strip() + "\n"
    "END_NODE_TABLE_TSV\n"
    "BEGIN_COO_TSV\n"
    + str(coo).strip() + "\n"
    "END_COO_TSV\n"
    "ENTRANCE_NODE_IDS:\n"
    + ", ".join(map(str, entrance_list))
    )

    print(input_fp)

    response = chat(
        model=model,
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': input_fp}],
        format=floorplan_schema,  # Use Pydantic to generate the schema or format=schema
        think = think,
        options={
            'seed' : seed,
            # 'num_predict' : 1000,
            'temperature': temp}  # Make responses more deterministic
        )
    

    try:
        fp_graph_out = FloorplanGraphBase.model_validate_json(response.message.content)
        return fp_graph_out
    except:
        return None
