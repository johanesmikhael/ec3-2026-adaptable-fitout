from enum import Enum



class Preference:
    min_area = 2.0
    vis_distance = 10.0
    slenderness_thresh = 0.5
    small_area_thresh = 0.2
    join_offset = 0.02
    min_shared_len=0.1


BOUNDARY_TYPE = [   'EMPTY',
                    'WALL',
                    'WINDOW',
                    'DOOR']

vis_dist = 5.0



COLORS_BOUNDARY = ["#00000000", # EMPTY 
                  "#cbcbcbff", # WALL
                  "#357dc672", # WINDOW
                  "#50371c83", # DOOR
                  "#815c00ff", # PARTITION
                  ] 


class BoundaryType(Enum):
    EMPTY = 0
    WALL = 1
    WINDOW = 2
    DOOR = 3
    PARTITION = 4

class AdjacencyType(Enum):
    OPEN = 0
    DOOR = 1
    WINDOW = 2
    PARTITION = 3

  
COLORS_ADJ = ["#C2C2C2", # OPEN 
            "#FF0000", # DOOR
            "#0D00FF", # WINDOW
            "#00ff00", # PARTITION
            ] 


class PolygonType(Enum):
    FLOOR = 0
    DOOR = 1
    WINDOW = 2


class ZoneType(Enum):
    UNDEFINED = 0
    SERVICE = 1
    CIRCULATION = 2
    WORK = 3
    MEETING = 4
    SUPPORT = 5


COLORS_ZONE = ["#000000", # UNDEFINED 
            "#ff6464", # SERVICE
            "#878787", # CIRCULATION
            "#ffff00", # WORK
            "#002aff", # MEETING
            "#00ff62", # SUPPORT
            ] 


class AccessType(Enum):
    UNDEFINED = 0
    OPEN = 1
    DOOR = 2
    WINDOW = 3


COLORS_ACCESS = ["#505050", # UNDEFINED 
            "#c2c2c2", # OPEN
            "#FF7B00", # DOOR
            "#00B7FA", # WINDOW
            ] 



# based on https://officesnapshots.com/

space_classification = {
    "WORK": [
      "open office",
      "private office",
      "work lounge"
    ],
    "MEETING": [
      "assembly room",
      "boardroom",
      "brainstorm room",
      "breakout space",
      "large meeting room",
      "small meeting room",
      "large open meeting space",
      "meeting point",
      "small open meeting space",
      "training room"
    ],
    "SUPPORT": [
      "bar",
      "cafeteria",
      "child care",
      "games room",
      "gym",
      "library",
      "massage room",
      "phone study booth",
      "reception area"
    ],
    "SERVICE": [
      "restroom",
      "pantry",
      "kitchen",
      "locker area",
      "bike storage"
    ],
    "CIRCULATION": [
      "elevator lobby",
      "corridor",
      "stairs",
      "elevator"
    ],
}


