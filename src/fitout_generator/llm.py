from infer.ollama import predict_graph as predict_graph_ollama, predict_graph_async as predict_graph_ollama_async

from typology.constant import space_classification
from copy import deepcopy


# -----------------------------------------------------------------------------
#  LLM
# -----------------------------------------------------------------------------

def get_program_ratio_prompt(G_fp, area_ratio_config):
    """
    area_ratio_config example:
    {
      "id": "base",
      "ratios": {
        "WORK": 0.50,
        "MEETING": 0.20,
        "SUPPORT": 0.10,
        "SERVICE": 0.10,
        "CIRCULATION": 0.10,
      },
      "description": "Default balanced mix..."
    }
    """

    # ---- total usable area ----
    total_area = sum(a for _, a in G_fp.nodes(data="area") if a is not None)

    id_str = area_ratio_config.get("id", "unnamed")
    ratios = area_ratio_config["ratios"]
    description = area_ratio_config.get("description", "")

    # ---- header ----
    txt = ""
    txt += f"Program Typology: {id_str}\n"
    if description:
        txt += f"Description: {description}\n\n"

    txt += f"Total usable area: {int(round(total_area))} m2.\n"
    txt += "Target program distribution:\n"

    # ---- detailed area breakdown ----
    for zone, frac in ratios.items():
        req_area = round(frac * total_area)
        percentage = round(frac * 100)

        # zone name is already a string (from YAML)
        zone_name = zone  

        txt += f"- {zone_name}: {req_area} m2 ({percentage}%)\n"

    return txt


def get_rules_prompt(rules_config):
    """
    Convert YAML rule config into a structured LLM prompt.
    Expects rules_config["rules"] to be a list of rule dicts.
    """


    txt = ""
    txt += "### Spatial Constraint Rules\n"
    txt += "These rules define required, forbidden, preferred, and structural spatial conditions for evaluating workspace layouts.\n\n"

    # Group rules by type for readability
    grouped = {"hard": [], "soft": []}
    for r in rules_config:
        grouped["hard" if r["type"] == "hard" else "soft"].append(r)

    # ------------------------------------------
    # HARD RULES (STRICT CONSTRAINTS)
    # ------------------------------------------
    txt += "#### HARD RULES (strict / must satisfy)\n\n"
    for r in grouped["hard"]:
        txt += f"- **{r['id']}**\n"
        txt += f"  - Predicate: `{r['predicate']}`\n"
        txt += "  - Arguments:\n"
        for k, v in r.get("args", {}).items():
            txt += f"      - {k}: {v}\n"
        if r.get("description"):
            txt += f"  - Description: {r['description'].strip()}\n"
        txt += "\n"

    # ------------------------------------------
    # SOFT RULES (preferential / weighted)
    # ------------------------------------------
    txt += "#### SOFT RULES (preferences / weighted scoring)\n\n"
    for r in grouped["soft"]:
        txt += f"- **{r['id']}**\n"
        txt += f"  - Predicate: `{r['predicate']}`\n"
        txt += f"  - Weight: {r.get('weight', 1.0)}\n"
        if "target_min" in r:
            txt += f"  - Target minimum: {r['target_min']}\n"
        txt += "  - Arguments:\n"
        for k, v in r.get("args", {}).items():
            txt += f"      - {k}: {v}\n"
        if r.get("description"):
            txt += f"  - Description: {r['description'].strip()}\n"
        txt += "\n"

    return txt


def fp_pydantic_to_graph(G_fp, fp):
    if fp is not None:
        G_fp = deepcopy(G_fp)

        # sanity check:
        for n in fp.nodes:
            if n.id not in G_fp:
                print(f'{n} is not in graph')


        for e in fp.edges:
            if (e.u, e.v) not in G_fp.edges:
                print(f'{e} is not in graph')

        try:
            # assign properties to exising graph
            for n in fp.nodes:
                G_fp.nodes[n.id]['cell_type'] = n.zone


            for e in fp.edges:
                G_fp[e.u][e.v]['type'] = e.access
        except:
            return None
        return G_fp
    

def infer_ollama(G_fp, prompt, model='gemma3:4b', seed=42, thinking=False, temp=0.0, system_prompt=None, num_gpu=None, num_ctx=None):
    fp = predict_graph_ollama(G_fp, prompt, seed, model=model, temp=temp, think=thinking, system_prompt=system_prompt, num_gpu=num_gpu, num_ctx=num_ctx)
    return fp_pydantic_to_graph(G_fp, fp)


async def infer_ollama_async(G_fp, prompt, model='gemma3:4b', seed=42, thinking=False, temp=0.0, system_prompt=None, num_gpu=None, num_ctx=None, client=None, base_url=None):
    """
    Async variant of infer_ollama; useful for dispatching multiple LLM calls in parallel.
    """
    fp = await predict_graph_ollama_async(
        G_fp,
        prompt,
        seed,
        model=model,
        temp=temp,
        think=thinking,
        system_prompt=system_prompt,
        num_gpu=num_gpu,
        num_ctx=num_ctx,
        client=client,
        base_url=base_url,
    )
    return fp_pydantic_to_graph(G_fp, fp)
