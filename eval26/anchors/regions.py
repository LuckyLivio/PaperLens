"""Hand-located PDF grid geometry for the historical *context oracle* only.

Each band describes all printed columns and all successive rows in the selected
table fragment, including control rows. Coordinates are in top-left PDF points.
Numbers in this file are positions, never reported measurements or answer keys.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    page: int
    columns: tuple  # x boundaries, one more than the number of columns
    head: tuple  # y lower/upper bounds, optionally overridden per column
    data: tuple  # consecutive y boundaries for the printed rows
    blocks: tuple  # (original block number, count of consecutive body rows)
    caption: tuple  # x0, y0, x1, y1
    groups: tuple = ()  # (first col, past last col, y0, y1)
    header_bands: tuple = ()  # (first col, past last col, y0, y1)
    shared_first: int = 1  # number of rows spanned by first-column cells
    section: tuple = ()  # optional subtable header (y0, y1)


TABLES = {
    "v202-bendinelli23a": (
        Grid(8, (55, 175, 240, 295), (596, 613), (613, 625, 636, 650), ((77, 3),), (53, 659, 294, 717)),
    ),
    "v202-kamienny23a": (
        Grid(8, (55, 158, 215, 291), (330, 345), (345, 359, 371, 385), ((85, 3),), (53, 293, 294, 329)),
    ),
    "v202-chu23b": (
        Grid(
            7,
            (55, 140, 192, 225, 268, 321, 381, 437, 488, 542),
            (275, 300),
            (300, 312, 324, 338),
            ((77, 3),),
            (53, 253, 543, 275),
        ),
    ),
    "v206-kumagai23a": (
        Grid(
            16,
            (147, 185, 227, 270, 317, 364, 412, 463),
            (89, 106),
            (106, 118, 134),
            ((127, 2),),
            (125, 70, 487, 85),
        ),
    ),
    "v202-cohen23b": (
        Grid(
            9,
            (102, 231, 319, 409, 493),
            (98, 117),
            (117, 129, 140, 152, 163, 174, 186, 197, 208, 220, 231, 246),
            ((93, 11),),
            (53, 72, 540, 86),
            groups=((1, 4, 86, 98),),
        ),
    ),
    "v202-covert23a": (
        Grid(
            19,
            (143, 194, 227, 259, 291, 323, 355, 387, 419, 451),
            (89, 105),
            (105, 117, 131),
            ((140, 2),),
            (208, 72, 391, 89),
        ),
    ),
    "v202-duan23d": (
        Grid(
            30,
            (55, 80, 136, 190, 246, 300, 356, 409, 485, 542),
            (210, 223),
            (223, 235, 245, 254, 268),
            ((217, 1), (218, 3)),
            (53, 278, 544, 303),
            groups=tuple((i, i + 2, 199, 210) for i in (1, 3, 5, 7)),
        ),
    ),
    "v202-gerstgrasser23a": tuple(
        Grid(
            24,
            (110, 218, 270, 392, 485),
            (208 + d, 222 + d),
            tuple(i + d for i in (222, 234, 246, 260)),
            ((b, 3),),
            (110, 178, 485, 192),
            section=(192 + d, 208 + d),
        )
        for d, b in ((0, 214), (70, 215))
    ),
    "v202-jia23a": (
        Grid(
            15,
            (70, 164, 250, 328, 394, 464, 533),
            (612, 628),
            (628, 639, 651, 663, 675, 687, 701),
            ((118, 6),),
            (68, 586, 535, 601),
            groups=((0, 1, 601, 612), (1, 2, 601, 612), (2, 4, 601, 612), (4, 6, 601, 612)),
        ),
    ),
    "v206-huang23c": (
        Grid(
            7,
            (312, 375, 417, 444, 471, 504, 550),
            (70, 84),
            (84, 96, 108, 120, 134),
            ((81, 4),),
            (312, 140, 552, 204),
        ),
    ),
    "v202-deng23d": (
        Grid(
            11, (177, 260, 299, 338, 378, 418), (248, 266), (266, 279, 293), ((87, 2),), (146, 234, 451, 248)
        ),
    ),
    "v206-lee23b": (
        Grid(
            20,
            (184, 240, 381, 427),
            (274, 295),
            (
                295,
                314,
                326,
                338,
                350,
                362,
                374,
                386,
                398,
                410,
                422,
                434,
                446,
                458,
                470,
                482,
                494,
                506,
                518,
                530,
                542,
                555,
            ),
            ((154, 21),),
            (198, 258, 416, 274),
        ),
    ),
    "v202-dimitriadis23a": (
        Grid(
            9,
            (304, 360, 398, 448, 498, 543),
            (152, 166),
            (166, 181, 192, 201, 211, 220, 230, 239, 249, 258, 268, 277, 287, 301, 315, 330),
            ((85, 1), (86, 14)),
            (305, 65, 546, 128),
            groups=((1, 3, 136, 152), (3, 5, 136, 152)),
        ),
    ),
    "v216-dai23a": (
        Grid(
            7,
            (53, 184, 218, 257, 298, 334, 365, 401, 430, 458, 486, 518, 542),
            (123, 148),
            (148, 162, 175, 186, 197, 208, 219, 231),
            ((72, 1), (73, 6)),
            (51, 60, 544, 100),
            groups=(
                (1, 3, 108, 123),
                (3, 5, 108, 123),
                (5, 10, 108, 123),
                (5, 7, 123, 134),
                (7, 10, 123, 134),
            ),
            header_bands=((5, 10, 134, 148),),
        ),
    ),
    "v202-desai23a": (
        Grid(
            6,
            (309, 364, 405, 435, 461, 488, 515, 542),
            (274, 287),
            (287, 299, 312, 324, 336, 348, 361),
            ((69, 6),),
            (305, 372, 546, 409),
            groups=((2, 7, 261, 274),),
            shared_first=2,
        ),
    ),
    "v206-nikolentzos23a": (
        Grid(
            8,
            (145, 219, 269, 318, 368, 417, 467),
            (106, 120),
            (120, 129, 137, 145, 153, 161, 169, 177, 189, 202),
            ((82, 9),),
            (60, 69, 552, 99),
        ),
    ),
}
