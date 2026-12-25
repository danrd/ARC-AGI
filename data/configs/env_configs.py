"""The action vocabulary: action types, colours and directions, and which agent uses which types."""
#: Declared, dispatched, and doing nothing: World.apply_transform returns the
#: grid untouched for each of these (verified over 43 applications apiece on
#: real tasks). They are kept in ACTION_TYPES so the dispatch-coverage tests
#: still account for them, and excluded from the vocabulary a search is given
#: - four of 89 action slots that the search would otherwise keep trying.
UNIMPLEMENTED_ACTIONS = {"copy", "copy_input", "paste", "cut"}

ACTION_TYPES = {
                "color": ["recolor", "color_inversion", "color_inner_part", "color_inner_holes", "color_outer_holes", "dense_outer_contour",
                          "part_recolor"],
                "modification": ["upscale_4"],
                "shift": ["shift_object", "swap"],
                "gravity": ["gravity", "edge_gravity", "edge_gravity_bottom", "directed_gravity"],
                "emission": ["emission", "emission_with_turn_left_collision", "emission_with_turn_right_collision", "emission_with_recolor_collision",
                             "emission_with_contour_collision", "emission_with_collision_stop", "emission_with_object_recolor"],
                "merge": ["merge", "center_merge", "color_merge"],
                "rotation": ["rotate90", "fliplr", "flipud"],
                "symmetry": ["symmetry_reflection", "symmetric_restoration"],
                "exchange": ["color_swap", "shape_swap", "color_copy", "shape_copy"],
                "edit": ["copy", "copy_input", "paste", "cut"],
                "alignment": ["x_alignment", "y_alignment"],
                "connection": ["shortest_path", "background_shortest_path_left", "background_shortest_path_right", "contour_connection"],
}

#: The vocabulary of coordinate addressing - an action (transform, i1, j1,
#: i2, j2) naming two cells rather than two objects. Kept out of
#: ACTION_TYPES and every roster on purpose: an object-addressed env has no
#: cells to hand these, and the two vocabularies do not overlap. See
#: rl.arc_transformators.fill_rectangle, draw_line and fill_triangle.
COORDINATE_ACTIONS = ["fill", "line", "triangle"]
TWO_OBJECTS_ACTION_TYPES = ["swap", "merge", "center_merge", "color_merge", "x_alignment", "y_alignment", "shortest_path", "background_shortest_path_left", "background_shortest_path_right", "contour_connection",
                            "color_swap", "shape_swap", "color_copy", "shape_copy", "gravity"]
COLORS_MAPPING = {0: 'black', 1: 'blue', 2: 'red', 3: 'green', 4: 'yellow',
                  5: 'gray', 6: 'magenta', 7: 'orange', 8: 'sky', 9: 'brown', 10: 'white'
}
ALL_COLORS = ["black", "blue", "red", "green", "yellow", "gray", "magenta", "orange", "sky", "brown"]
ALL_DIRECTIONS = ["N", "W", "E", "S", "NW", "NE", "SW", "SE"]
MAIN_DIRECTIONS = ["N", "W", "E", "S"]
COLOR_DEPENDENT_ACTIONS = ["recolor", "shortest_path", "background_shortest_path_left", "background_shortest_path_right",
                           "outer_contour", "contour_connection",
                           "emission", "emission_with_turn_left_collision", "emission_with_turn_right_collision",
                           "emission_with_recolor_collision", "emission_with_contour_collision", "color_inner_holes",
                           "color_outer_holes", "color_inner_part", "emission_with_collision_stop", "emission_with_object_recolor",
                           "dense_outer_contour", "fill", "line", "triangle", "part_recolor"
                          ]
DOUBLE_COLOR_DEPENDENT_ACTIONS = ["contour_connection", "emission_with_object_recolor", "emission_with_recolor_collision", "emission_with_contour_collision",
                                  "part_recolor"]
DIRECTION_DEPENDENT_ACTIONS = ["emission", "emission_with_turn_left_collision", "emission_with_turn_right_collision", "emission_with_object_recolor",
                               "emission_with_recolor_collision", "emission_with_contour_collision", "emission_with_collision_stop",
                               "shift_object", "directed_gravity"
                              ]
AGENT2ACTIONS = {
    'highlighter': ["submit", "recolor", "color_inversion", "part_recolor"],
    'modifier': ["submit", "color_inner_part", "color_inner_holes", "color_outer_holes",
                 "recolor", "outer_contour", "color_inversion", "emission", "part_recolor"],
    'connector': ["submit", "recolor", "shift_object", "outer_contour", "color_inner_part", "shortest_path",
                  "background_shortest_path_left", "background_shortest_path_right", "contour_connection",
                  "emission",],
    'shifter': ["submit", "recolor", "gravity", "edge_gravity", "edge_gravity_bottom", "directed_gravity",
                "x_alignment", "y_alignment",
                "shift_object", "swap", "merge", "center_merge", "color_merge"],
    'connector_extended': ["submit", "recolor", "shift_object", "outer_contour", "color_inner_part", "shortest_path",
              "background_shortest_path_left", "background_shortest_path_right", "contour_connection",
              "emission", "emission_with_turn_left_collision", "emission_with_turn_right_collision",
              "emission_with_recolor_collision", "emission_with_contour_collision",
              "emission_with_collision_stop", "emission_with_object_recolor",],
}

#: What a task's actions address, by the agent it is labelled with. The base
#: case is decided here rather than per task: the label already says what
#: kind of change the task makes, and the two vocabularies do not overlap.
#: An agent absent from this map gets objects, which is what every task got
#: before coordinates existed.
#:
#: Only constructor is sent to coordinates. Measured on 121 labelled tasks
#: as whether any single action of each vocabulary moves the grid towards
#: the target at all:
#:
#:   agent        tasks  objects move it  only the coordinate one does
#:   constructor     43        24             19 (44%)
#:   connector       16        11              5 (31%)
#:   modifier        28        23              5 (18%)
#:   shifter         21        20              1
#:   highlighter      5         5              0
#:
#: constructor's role is to colour background cells, it has no object
#: roster, and nearly half its tasks cannot be moved by any object action.
#: connector was on coordinates too, decided by the share of changed cells
#: that were background (a median of 1.00, like constructor) - which is not
#: the criterion: its own roster paints background by construction, as
#: paths between objects, and object actions move 69% of its tasks. It has
#: the better claim on generalising, too - a path between two objects
#: transfers to the held-out grid, a pair of absolute cells does not.
AGENT2ADDRESSING = {
    'constructor': 'coordinates',
}

#: The searches a task's object vocabulary is narrowed by: one per agent
#: roster, each over that agent's actions only, and None - the whole
#: generated vocabulary - as the fallback for tasks no roster covers. The
#: agents are the prior: a search does not have to try everything and
#: intersect with a roster afterwards, it can try each roster.
#:
#: Measured on 60 shape-preserving training tasks (first pair, four main
#: directions, 60 s per search): one search over the whole vocabulary
#: solved 9; the roster searches solved 15 between them - 8 the full one
#: did not, and 2 it did (67385a82, b8cdaf2b, which need actions no roster
#: holds; hence the fallback). The best roster search reached a higher peak
#: than the full one on 28 tasks and a lower one on 6. connector_extended
#: is left out: it is connector with every collision variant added, 188
#: names against 44, the slowest of them, and solved nothing connector or
#: another roster did not.
SEARCH_BRANCHES = ('highlighter', 'modifier', 'connector', 'shifter', None)

#: The action types searched before any branch (rl.search_hints.
#: search_branches): a pair they reproduce is not searched further, since
#: the branches would find the same thing wider and slower.
#:
#: The four types that appeared in the most solutions on 120 training tasks
#: - recolor (12), color_inner_part (7), color_outer_holes (4),
#: outer_contour (3). Measured as the first stage of a staged search against
#: the branches on 280 tasks (first pair, 60 s per search): they alone
#: solved 21 of the 31 training tasks and 15 of the 25 evaluation tasks the
#: branches solved. The later stages - adding the rest of the rosters, then
#: everything, and continuing from the furthest grid the stage before
#: reached - solved fewer tasks than the branches did (22 against 25 on the
#: evaluation set: a stage of seventeen types is wide where a roster is
#: deep), and continuing from a reached grid solved one task of 52, so only
#: this first stage is kept. Not ranked by how often a type moves the grid:
#: contour_connection gave the largest single-step gain on 28 training
#: tasks and was in none of their solutions.
SEARCH_BASE = ('recolor', 'color_inner_part', 'color_outer_holes', 'outer_contour')


#: What each transform does, in words, for a reader who has never seen the
#: vocabulary. Not derived from the names: several of them mislead. Read
#: against the implementations in rl/arc_world.py's dispatch and
#: rl/arc_transformators.py, and that is the only thing that makes them
#: true - `color_outer_holes` fills the concave notches of an outline
#: rather than any hole outside it, and `dense_outer_contour` paints the
#: unoccupied edge of the object's bounding rectangle rather than a
#: contour of the object.
#:
#: `{colour}` is the colour the action paints with, `{second}` a second
#: colour where a transform takes one, `{direction}` a compass direction,
#: and `{other}` the second object. rl.search_hints.describe_action fills
#: whichever the name carries.
TRANSFORM_DESCRIPTIONS = {
    "submit": "hand in the grid as it stands",

    # One object, painting
    "recolor": "repaint every cell of the shape to {colour}",
    "part_recolor": "repaint the shape's cells of {second} to {colour}, leaving its other colours as they are",
    "color_inner_holes": "fill the enclosed empty regions inside the shape with {colour}",
    "color_outer_holes": "fill the concave notches along the shape's outline with {colour}",
    "color_inner_part": "paint the shape's interior - its cells other than its border - {colour}",
    "outer_contour": "draw a border of {colour} around the shape",
    "dense_outer_contour": "paint {colour} on the cells of the shape's bounding "
                           "rectangle edge that the shape does not already occupy",
    "color_inversion": "swap the shape with its holes: the cells it occupies become "
                       "background and the empty cells around and inside it take its colour",

    # One object, moving or reshaping
    "rotate90": "rotate the shape a quarter turn in place",
    "fliplr": "mirror the shape left to right in place",
    "flipud": "mirror the shape top to bottom in place",
    "shift_object": "move the shape one cell {direction}",
    "edge_gravity": "move the shape until it meets the nearest edge of the grid",
    "edge_gravity_bottom": "move the shape down until it meets the bottom edge",
    "directed_gravity": "push the shape {direction} until it touches another shape or the edge of the grid",
    "upscale_4": "double the shape in both directions, each cell becoming a 2x2 block",
    "symmetric_restoration": "mirror the shape left to right, then mirror the result "
                             "top to bottom, so a quarter of a symmetric figure "
                             "becomes the whole of it",
    "symmetry_reflection": "add a mirrored copy of the shape on whichever of its four "
                           "sides leaves the result compact and overlapping nothing",

    # One object, emitting
    "emission": "shoot a line of {colour} out of the shape towards {direction}",
    "emission_with_collision_stop": "shoot a line of {colour} out of the shape towards "
                                    "{direction}, stopping where it meets something",
    "emission_with_turn_left_collision": "shoot a line of {colour} out of the shape "
                                         "towards {direction}, turning left where it "
                                         "meets something",
    "emission_with_turn_right_collision": "shoot a line of {colour} out of the shape "
                                          "towards {direction}, turning right where it "
                                          "meets something",
    "emission_with_recolor_collision": "shoot a line of {colour} out of the shape "
                                       "towards {direction}, continuing in {second} "
                                       "after it meets something",
    "emission_with_contour_collision": "shoot a line of {colour} out of the shape "
                                       "towards {direction}, drawing a {second} border "
                                       "around whatever it meets",
    "emission_with_object_recolor": "shoot a line of {colour} out of the shape towards "
                                    "{direction}, repainting to {second} whatever it meets",

    # Two objects
    "shortest_path": "join the two shapes with a line of {colour} along the shortest "
                     "route between them",
    "background_shortest_path_left": "join the two shapes with a line of {colour} along "
                                     "the shortest route that stays on background cells, "
                                     "keeping left where the route forks",
    "background_shortest_path_right": "join the two shapes with a line of {colour} along "
                                      "the shortest route that stays on background cells, "
                                      "keeping right where the route forks",
    "contour_connection": "draw a rectangle of {colour} with the two cells at opposite "
                          "corners, filling it with {second}",
    "gravity": "move {other} until it touches the shape, by the shortest distance",
    "merge": "move {other} onto the shape's position",
    "center_merge": "move {other} to the centre of the shape",
    "color_merge": "move {other} onto the cell of the shape that shares its colour, "
                   "nearest the shape's centre",
    "swap": "exchange the positions of the shape and {other}",
    "color_swap": "exchange the colours of the shape and {other}",
    "shape_swap": "exchange the outlines of the shape and {other}, each keeping its "
                  "own position and colour",
    "color_copy": "repaint the shape in the colour of {other}",
    "shape_copy": "give the shape the outline of {other}, keeping its own position "
                  "and colour",
    "x_alignment": "move {other} to line up with the shape along the x axis",
    "y_alignment": "move {other} to line up with the shape along the y axis",
}
