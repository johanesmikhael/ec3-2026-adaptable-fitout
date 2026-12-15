from fitout_generator.predicates import PREDICATES, _zone_name


def evaluate_rule(G, rule, zone_attr="zone"):
    pred_fn = PREDICATES[rule["predicate"]]
    args = rule.get("args", {})

    # Penalize missing zones 
    zone_keys = [k for k in args if "zone" in k]
    for zk in zone_keys:
        z = args[zk]
        exists = any(_zone_name(d.get(zone_attr)) == z for _, d in G.nodes(data=True))
        if not exists:
            if rule["type"] == "hard":
                return {
                    "kind": "hard",
                    "pass_ratio": 0.0,
                    "value": 0.0,
                    "details": {"missing_zone": z}
                }
            else:
                weight = float(rule.get("weight", 1.0))
                return {
                    "kind": "soft",
                    "score": 0.0,
                    "weight": weight,
                    "value": 0.0,
                    "details": {"missing_zone": z}
                }

    # Call predicate
    val = pred_fn(G, zone_attr=zone_attr, **args)

    # Convert booleans to numeric
    if isinstance(val, bool):
        val = float(val)

    # -----------------------
    # HARD RULE (pass/fail)
    # -----------------------
    if rule["type"] == "hard":
        return {
            "kind": "hard",
            "pass_ratio": float(val),
            "value": float(val),
            "details": {"value": val}
        }

    # -----------------------
    # SOFT RULE (weighted)
    # -----------------------
    weight = float(rule.get("weight", 1.0))
    target = float(rule.get("target_min", 1.0))
    score = min(1.0, val / target)

    return {
        "kind": "soft",
        "score": score,
        "weight": weight,
        "value": val,
        "details": {"value": val}
    }



def evaluate_zone_rules(G, rules, zone_attr="zone", hard_weight=0.4):
    """
    Evaluate a list of unified rules (hard + soft).
    Returns:
      {
        "summary": {
            "hard_pass_rate": float,
            "soft_weighted_score": float,
            "overall_score_0_100": float,
        },
        "per_rule": {rule_id: {...}},
      }
    """

    per_rule = {}
    hard_scores = []
    soft_scores = []

    for r in rules:
        rid = r["id"]
        out = evaluate_rule(G, r, zone_attr)

        per_rule[rid] = out

        if out["kind"] == "hard":
            hard_scores.append(out["pass_ratio"])
        else:  # soft
            soft_scores.append((out["score"], out["weight"]))

    # ------------------------
    # HARD AGGREGATION
    # ------------------------
    hard_pass_rate = (
        sum(hard_scores) / len(hard_scores)
        if hard_scores else 1.0
    )

    # ------------------------
    # SOFT AGGREGATION
    # ------------------------
    if soft_scores:
        sw = sum(w for _, w in soft_scores)
        soft_weighted_score = (
            sum(s * w for s, w in soft_scores) / sw
            if sw > 0 else 1.0
        )
    else:
        soft_weighted_score = 1.0

    # ------------------------
    # OVERALL SCORE (1–100)
    # ------------------------
    overall = 100 * (hard_weight * hard_pass_rate +
                     (1 - hard_weight) * soft_weighted_score)

    return {
        "summary": {
            "hard_pass_rate": round(hard_pass_rate, 3),
            "soft_weighted_score": round(soft_weighted_score, 3),
            "overall_score_0_100": round(overall, 1),
            "hard_weight": hard_weight
        },
        "per_rule": per_rule
    }