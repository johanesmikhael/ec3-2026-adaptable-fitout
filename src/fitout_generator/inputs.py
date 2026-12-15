from typology.constant import ZoneType


zone_rules = [
  # --- Required (hard) ---
  {"id":"R_work_on_circ",     "type":"required", "from_zone":"WORK",     "to_zone":"CIRCULATION", "max_hops":1},
  {"id":"R_meet_on_circ",     "type":"required", "from_zone":"MEETING",  "to_zone":"CIRCULATION", "max_hops":1},
  {"id":"R_support_on_circ",  "type":"required", "from_zone":"SUPPORT",  "to_zone":"CIRCULATION", "max_hops":1},
  {"id":"R_service_on_circ",  "type":"required", "from_zone":"SERVICE",  "to_zone":"CIRCULATION", "max_hops":1},

  # Keep corridor self-sufficient; meetings must not bridge it
  {"id":"R_circ_connected",   "type":"structural","predicate":"subgraph_connected","zone":"CIRCULATION"},
  {"id":"R_meet_not_separator","type":"structural","predicate":"no_separator","separator_zone":"MEETING","terminal_zone":"CIRCULATION"},

  # --- Forbidden (hard) ---
  {"id":"F_meet_service_adj", "type":"forbidden","from_zone":"MEETING","to_zone":"SERVICE","max_hops":1},
  {"id":"F_work_service_adj", "type":"forbidden","from_zone":"WORK",   "to_zone":"SERVICE","max_hops":1},

  # --- Preferred (soft) ---
  {"id":"S_work_meet_near",   "type":"preferred","from_zone":"WORK",   "to_zone":"MEETING","max_hops":2, "weight":1.0},
  {"id":"S_work_support_near","type":"preferred","from_zone":"WORK",   "to_zone":"SUPPORT","max_hops":2, "weight":1.0},
  {"id":"S_support_service_near","type":"preferred","from_zone":"SUPPORT","to_zone":"SERVICE","max_hops":2, "weight":0.8},
  {"id":"S_meet_entrance_near","type":"preferred","from_zone":"MEETING","to_zone":"CIRCULATION","max_hops":2, "weight":0.8},  # via corridor network toward entrances
  {"id":"S_circ_purity",      "type":"structural","predicate":"pure_corridor_paths_share","terminal_zone":"CIRCULATION","target_min":1.0,"weight":1.0},
]

area_ratio = {ZoneType.WORK: 0.50,
                  ZoneType.MEETING: 0.2,
                  ZoneType.SUPPORT: 0.08,
                  ZoneType.SERVICE: 0.12,
                  ZoneType.CIRCULATION: 0.10}