"""Facade pattern of the Science Park II simulator (r2_3d.js, View3D.mkTextures) as geometry.

The simulator textures its walls with 64 px cells, one cell = one window bay x
one storey (bay width and storey height per style in FACADE), drawn on white
and multiplied by the wall colour. Fortress/ogre2 lights textured mesh
materials without the ambient term (walls facing away from the sun turn black),
so here the same pattern is built as thin coloured quads just in front of the
plain wall: the glass of each window and the window bands, at the positions
the simulator draws them (cell coordinates in px, y down from the top of the
storey).
"""

# bay width and storey height [m] of one cell (SP.FACADE)
FACADE = {"house": (3.6, 3.0), "block": (3.2, 3.1), "panel": (3.0, 2.8), "ribbon": (6.0, 3.3),
          "modern": (4.0, 3.7), "hall": (6.0, 6.0), "mesh": (4.0, 4.2), "church": (5.0, 9.0)}

# style -> [(x, y, w, h, colour)] in px of a 64 x 64 cell (glass and bands of mkTextures)
WINDOWS = {
    "house": [(22, 16, 20, 28, "#4b596b")],
    "block": [(10, 14, 18, 30, "#4b596b"), (37, 14, 18, 30, "#4b596b")],
    "panel": [(9, 16, 46, 26, "#46566b")],
    "ribbon": [(0, 14, 64, 28, "#3d4a5a")],
    "modern": [(5, 8, 26, 44, "#5a7388"), (33, 8, 26, 44, "#5a7388")],
    "hall": [(0, 6, 64, 9, "#56677a")],
    "mesh": [(3, 9, 58, 46, "#7d8894")],
    "church": [(24, 14, 16, 36, "#4c5466")],
}


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
