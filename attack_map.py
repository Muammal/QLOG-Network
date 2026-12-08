"""Simulated attack map for the CSV CAPTURE tab.

A capture CSV has no IP addresses, so the origin of each flagged packet is
SIMULATED: it is picked from a fixed list of cities by hashing the packet's
row number and source port (the same file always gives the same map). What is
real is the attack type of every arc and how many there are: both come from
analyze_log().

The world is drawn as a grid of dots from rough hand-placed coastlines, so the
map needs no download and works offline in a classroom.
"""
import json
import math

import numpy as np

# Rough coastlines as (longitude, latitude) rings. Good enough for a dot map.
LAND = [
    # North America
    [(-166, 68.5), (-163, 70.5), (-156, 71.3), (-145, 70), (-138, 69.3), (-128, 70.2), (-117, 69),
     (-108, 68.5), (-98, 68), (-94, 71), (-89, 69), (-90, 64), (-94, 61), (-93, 58.7), (-88, 56.5),
     (-82, 55), (-79.5, 52), (-79, 54.5), (-77, 58), (-78, 62), (-73, 62.5), (-70, 61), (-65, 60.3),
     (-64, 58), (-61, 56), (-57, 53), (-56, 51.5), (-59, 48.5), (-64, 48.5), (-66, 45), (-70, 43.5),
     (-70, 41.7), (-74, 40.5), (-76, 37), (-76, 35), (-81, 31.5), (-80, 27), (-80.5, 25.2),
     (-81.7, 26.5), (-82.7, 28), (-84, 30), (-89, 30.2), (-94, 29.5), (-97.3, 27.5), (-97.7, 24),
     (-97.5, 21), (-96, 19), (-94.5, 18.2), (-91, 18.7), (-90.5, 21), (-87, 21.5), (-87.5, 18),
     (-88.2, 15.8), (-84, 15.8), (-83.3, 11), (-81.5, 9), (-79.5, 9.4), (-77.5, 8.5), (-79, 7.5),
     (-80, 7.3), (-85.7, 10), (-87.5, 13), (-91.5, 14), (-94, 16), (-96.5, 15.7), (-100, 17),
     (-105.5, 20), (-105.7, 23), (-108.5, 25.5), (-112.5, 29), (-114.7, 31.7), (-114.3, 30),
     (-112, 27), (-110, 24), (-109.5, 23), (-112, 25), (-114.5, 28), (-116.5, 31.5), (-117.2, 32.6),
     (-120.6, 34.5), (-122.5, 37.8), (-124.2, 40.4), (-124.5, 43), (-124, 46.3), (-124.7, 48.4),
     (-123, 49), (-127, 50.5), (-130, 54), (-133, 57), (-136, 58.5), (-140, 59.8), (-146, 60.8),
     (-150, 59.5), (-152, 58), (-156, 57), (-158.5, 56), (-162, 55), (-164.5, 54.5), (-161, 58.5),
     (-162, 60.5), (-165, 62.5), (-164.5, 64.5), (-168, 65.7)],
    # Greenland and the Canadian Arctic
    [(-73, 78), (-60, 82), (-40, 83.5), (-22, 82), (-18, 77), (-20, 72), (-22, 70), (-26, 68.5),
     (-32, 68), (-38, 65.5), (-42, 62), (-44, 60), (-48, 61), (-51, 64), (-53, 67), (-55, 70.5),
     (-58, 75.5), (-66, 76.5)],
    [(-62, 66.5), (-66, 62.5), (-71, 63), (-74, 64.5), (-78, 64.5), (-81, 67), (-84, 69.5), (-90, 72),
     (-80, 73.7), (-72, 71), (-68, 69)],
    [(-90, 77), (-75, 79), (-62, 82.5), (-80, 83), (-95, 80.5)],
    [(-118, 70), (-104, 68.5), (-101, 70), (-104, 73), (-115, 73), (-119, 71.5)],
    [(-125, 71.5), (-120, 71.5), (-117, 74), (-124, 74.3)],
    [(-59.3, 47.6), (-56, 49.8), (-55.5, 51.6), (-53, 49.5), (-52.7, 47.5), (-55.5, 46.8)],
    [(-85, 21.9), (-82, 23.1), (-80, 23.1), (-76, 21.2), (-74.2, 20.2), (-77.5, 19.9), (-78.5, 21.5),
     (-81.8, 22.2)],
    [(-74.4, 19.7), (-72.5, 19.9), (-70, 19.7), (-68.4, 18.6), (-71.3, 17.6), (-74.4, 18.3)],
    # South America
    [(-77.5, 8.5), (-75.5, 10.8), (-72, 12.4), (-70, 11.5), (-66, 10.6), (-62, 10.7), (-60.5, 8.5),
     (-57, 6), (-52, 5), (-50, 1.8), (-48.5, -1), (-44.5, -2.5), (-40, -2.8), (-35, -5.5), (-35, -9),
     (-37, -12.5), (-39, -16), (-40, -20), (-41.5, -23), (-44.5, -23.3), (-48.5, -26), (-49, -28.5),
     (-51, -31), (-53, -33.7), (-55, -35), (-57.5, -35.5), (-57, -37), (-58, -38.7), (-62, -39),
     (-62.5, -41), (-65, -42.5), (-65.5, -45), (-67.5, -46.5), (-66, -48), (-68.5, -50.5),
     (-68.5, -52.3), (-68, -55), (-72, -53.5), (-74, -52), (-75.5, -50), (-74, -45), (-73.5, -41),
     (-73.5, -37), (-71.5, -32), (-71.4, -28), (-70.5, -23), (-70.2, -18.5), (-75, -15.5),
     (-76.5, -13), (-79.5, -7.5), (-81, -5), (-80.5, -2), (-80, 0.5), (-79, 1.5), (-77.5, 4), (-77.5, 7)],
    # Africa and Madagascar
    [(-17.5, 14.7), (-16.7, 12.5), (-15, 11), (-13, 9), (-11, 7), (-7.5, 4.4), (-4, 5.2), (1, 6),
     (4.5, 6.3), (6.5, 4.3), (8.5, 4.5), (9.5, 3), (9.8, 1), (9, -1), (11.8, -4.5), (13, -8.5),
     (13.5, -12), (12, -16.5), (11.7, -18), (14.5, -22.5), (15, -26.7), (16.5, -28.6), (18.4, -34),
     (20, -34.8), (22.5, -34), (25.6, -33.8), (28, -32.5), (30.5, -29.5), (32.5, -28.5), (32.8, -26),
     (35.5, -24), (35.3, -21.5), (34.7, -19.8), (36.8, -17.8), (40.5, -15), (40.5, -10.5), (39.5, -7),
     (39.2, -4.5), (41, -2), (43, 0.5), (46, 3), (48, 5), (51, 10.5), (51.2, 12), (48, 11.2),
     (44, 10.5), (43.3, 12), (42.5, 13.5), (41, 15), (39, 16.5), (38, 18.5), (37.2, 21), (36.5, 22.5),
     (35.5, 24.5), (34, 27), (32.6, 29.9), (32.3, 31.3), (29, 30.9), (25, 31.7), (20, 31), (19, 30.3),
     (15.5, 31.5), (13, 32.9), (11, 33.3), (10.2, 35), (11, 37), (9.5, 37.3), (5, 36.8), (0, 35.8),
     (-2, 35.1), (-5.4, 35.9), (-6.5, 34), (-9.5, 32.5), (-9.8, 30), (-13, 27.5), (-14.5, 26),
     (-16, 24), (-17, 21), (-16.2, 19), (-16.5, 16.5)],
    [(49.3, -12), (50.5, -15.5), (49.5, -17.5), (47.5, -24.5), (45, -25.5), (43.5, -22), (44.5, -16.3),
     (46.5, -15.8)],
    # Eurasia
    [(-5.6, 36), (-7.5, 37.1), (-9, 37), (-8.8, 40), (-8.9, 42.8), (-8, 43.7), (-4, 43.4),
     (-1.5, 43.4), (-1.2, 46), (-2.5, 47.3), (-4.7, 48.4), (-1.5, 48.7), (1.5, 50), (3, 51), (4, 51.8),
     (5, 53.3), (8.6, 53.8), (8.3, 55.5), (8.2, 57), (10.6, 57.7), (10.5, 56.2), (12.5, 54.5),
     (14, 54), (18, 54.8), (21, 55.5), (21.5, 57.5), (24, 57.4), (24, 59.3), (29.5, 59.9), (26, 60.4),
     (22.5, 60.3), (21.5, 61.5), (21.3, 63.2), (25, 65), (25.5, 65.7), (23, 65.8), (21, 64.5),
     (18.5, 63), (17.5, 62.3), (17.1, 60.7), (18.8, 59.6), (16.5, 57), (16, 56.2), (14.2, 55.4),
     (12.8, 55.8), (11.8, 58), (10.8, 59), (8, 58.1), (5.5, 58.8), (5, 61), (5.2, 62.5), (8, 63.5),
     (10.5, 64.5), (12.5, 66), (14, 67.5), (15.5, 68.5), (18, 69.7), (21, 70.2), (25, 71.1), (28, 71),
     (31, 70.3), (33, 69.4), (36, 69.1), (41, 67), (44, 68.4), (46, 68), (53, 68.5), (58, 68.8),
     (60, 69.8), (66, 69), (73, 73), (80, 72.5), (87, 75), (100, 77.5), (104, 77.5), (113, 73.8),
     (120, 73), (129, 72), (135, 71.5), (140, 72.5), (150, 71.5), (160, 70), (170, 69.9), (176, 69.5),
     (180, 68.8), (180, 65), (177, 62.5), (170, 60), (163, 59.8), (162, 58), (163, 56), (162, 54.5),
     (158.5, 52.5), (156.5, 51), (156, 53.5), (155.8, 57), (160, 61), (156, 61.5), (152, 59),
     (143, 59.3), (137.5, 54), (141, 52.5), (140.5, 48.5), (135.5, 43.6), (131, 42.6), (129.5, 41),
     (129.5, 36), (126.5, 34.5), (126.2, 37.6), (125.2, 39.5), (121.7, 40), (121, 40.8), (118, 39),
     (117.7, 38), (119, 37), (122.5, 37.3), (120, 35), (121.8, 31.5), (122, 30), (119.5, 26),
     (116.5, 22.9), (113.5, 22.3), (110, 21), (108, 21.5), (106.5, 20), (105.7, 18.5), (107.5, 16.5),
     (109.3, 13), (109, 11.5), (105, 8.6), (104.8, 10.4), (103, 10.5), (101, 12.7), (100, 13.5),
     (99.2, 10.3), (100.3, 7.3), (102, 6.2), (103.4, 4), (104.2, 1.4), (103.5, 1.3), (101.3, 2.9),
     (100.3, 5.5), (98.3, 8), (98.6, 10.3), (97.7, 15.6), (97.3, 16.6), (94.6, 16.2), (94.3, 18.8),
     (92.3, 20.7), (90, 22), (88, 21.7), (86.9, 20.6), (85, 19.3), (82.3, 16.6), (80.3, 15.5),
     (80, 13), (79.8, 10.3), (77.5, 8), (76.5, 8.9), (74.8, 12.8), (73.4, 16), (72.8, 19),
     (72.6, 21.4), (70.5, 20.9), (69, 22.4), (67.5, 23.9), (66.5, 25.4), (61.5, 25.2), (57.3, 25.8),
     (56.4, 27.1), (54, 26.7), (51.5, 27.9), (50.1, 30.2), (48, 30), (48.5, 28.5), (50, 26.5),
     (50.8, 24.8), (51.6, 24), (54, 24.2), (56, 26.3), (56.4, 24.9), (58.8, 23.5), (59.8, 22.3),
     (57.8, 19), (55.5, 17.3), (52, 16), (48.5, 14), (45, 12.8), (43.4, 12.7), (42.7, 16),
     (41, 19.5), (39.2, 21.5), (38.5, 23.8), (36.5, 26), (35, 28), (34.9, 29.5), (34.2, 31.3),
     (35, 32.8), (35.9, 35), (36, 36.7), (34.5, 36.8), (32.5, 36.1), (30.5, 36.4), (28, 36.7),
     (26.5, 38.5), (26.2, 40), (26, 40.8), (24, 40.8), (22.6, 40.5), (23.5, 38), (22, 36.5),
     (21.1, 37.9), (20.2, 39.5), (19.4, 41.8), (16, 43.5), (13.7, 45.6), (12.3, 45.3), (12.4, 44.2),
     (14, 42.5), (16, 41.4), (18.5, 40.2), (16.5, 39), (16, 38), (15.7, 40), (14, 40.8), (11, 42.5),
     (10.2, 43.9), (8.7, 44.4), (6.5, 43.1), (4.5, 43.5), (3, 43.2), (3.2, 42), (0.8, 41), (0, 39.5),
     (-0.5, 38.3), (-2, 36.8), (-4.5, 36.7)],
    # Islands of Europe and Asia
    [(-5.7, 50), (1.5, 51.2), (1.7, 52.7), (0, 53.5), (-1.5, 55.5), (-2, 57.5), (-3.5, 58.6), (-5, 58.6),
     (-6.2, 57), (-5.6, 55.3), (-4.8, 54.8), (-3, 54), (-3.1, 53.3), (-4.6, 53.2), (-4.2, 52.2),
     (-5.3, 51.7)],
    [(-6, 52.2), (-6, 54), (-7.5, 55.3), (-8.5, 54.6), (-10, 53.5), (-10.3, 51.8), (-8, 51.6)],
    [(-24, 65.5), (-22, 66.4), (-16, 66.5), (-13.5, 65.2), (-15, 64.3), (-18.7, 63.4), (-22.5, 63.8)],
    [(12.4, 38), (15.6, 38.3), (15.1, 36.7), (12.5, 37.6)],
    [(11, 78.5), (16, 80), (22, 80.4), (27, 80), (22, 77.5), (16, 76.5)],
    [(52, 71.5), (56, 73.5), (60, 76), (68, 77), (62, 75), (57, 72), (55, 70.7)],
    [(130, 31), (131.5, 31.5), (132, 33.8), (135, 33.5), (137, 34.6), (139.8, 35), (140.8, 35.7),
     (141, 38.3), (142, 39.6), (141.3, 41.4), (140, 40.5), (139.5, 38), (137, 37), (136, 35.7),
     (133, 35.5), (131, 34.4), (130, 33.5)],
    [(140, 41.5), (141.5, 42.5), (143.5, 42), (145.5, 43.3), (142, 45.5), (141.5, 45.3), (140.5, 43.2)],
    [(142, 46), (143.5, 46.5), (143, 49), (144, 52), (142.8, 54.3), (142, 52), (141.8, 48)],
    [(120.2, 22.6), (121, 22), (121.9, 24.5), (121.5, 25.3), (120.1, 23.5)],
    [(108.6, 19), (110.5, 20.1), (111, 19.6), (110, 18.2), (108.7, 18.5)],
    [(79.8, 8), (80.2, 9.8), (81.8, 7.5), (81.2, 6.2), (80, 6)],
    [(120, 18.5), (122.3, 18.5), (122, 16.5), (124, 13), (121, 13.8), (120.6, 15), (119.8, 16.5)],
    [(122, 7), (125.5, 9.8), (126.5, 7), (125.5, 5.8), (124, 6.5)],
    [(95.3, 5.6), (97.5, 5.2), (100.3, 2.2), (103.8, -1), (106, -3), (105.8, -5.8), (104.5, -5.9),
     (102.3, -4), (100.3, -0.8), (98.7, 1.7), (96, 4)],
    [(105.2, -6.8), (106, -5.9), (108.3, -6.2), (111, -6.4), (112.7, -6.9), (114.4, -7.8), (112.5, -8.4),
     (110, -8.1), (106.5, -7.4)],
    [(109, 1.8), (109.7, -0.5), (110.3, -2.9), (114.5, -3.8), (116.3, -3.5), (116, -1.3), (117.6, 0.8),
     (119, 5), (117.2, 7), (115.5, 5), (113, 3.2), (111, 1.6)],
    [(119, -5.5), (120.5, -5.5), (121, -2), (123.2, -1), (125, 1.5), (124, 0.8), (120.5, 0.8), (120, -1)],
    [(131, -1), (134, -0.9), (137, -1.5), (141, -2.6), (145.8, -4.9), (147.5, -6.2), (150.5, -10.6),
     (147, -10), (144, -7.6), (141, -9.1), (138, -8.3), (137.8, -5.3), (133, -4), (132, -2.8)],
    # Australia and New Zealand
    [(113.5, -22), (114, -26.4), (115, -29.5), (115, -34), (118, -35), (121, -33.8), (124, -33),
     (126, -32.3), (129, -31.6), (131.5, -31.5), (134, -32.5), (135.6, -34.8), (137.5, -33),
     (137.7, -35.7), (140, -37.8), (143.5, -38.8), (146.5, -39), (150, -37.5), (150.8, -34.5),
     (153, -31), (153.6, -28), (153, -25), (150.8, -22.5), (148.8, -20.2), (146.2, -18.8), (145.3, -15),
     (143.6, -14), (142.5, -10.7), (141.6, -13), (141.5, -16.5), (139.6, -17.5), (136, -15.8),
     (135.8, -13), (136.9, -12.2), (132.6, -11.5), (130, -13), (129.4, -14.8), (126, -14),
     (124.5, -16.4), (122.2, -18), (121, -19.6), (118.8, -20.3), (116.7, -20.6), (114.6, -21.8)],
    [(144.7, -40.7), (148.3, -40.9), (148, -43), (146, -43.6), (145, -42)],
    [(172.7, -34.4), (174.5, -36), (176, -37.5), (178.5, -37.7), (177, -39.2), (176.8, -40.2),
     (175.2, -41.6), (174.6, -39.8), (173.8, -39.2), (174.5, -37.5), (173, -35)],
    [(172.6, -40.5), (174.3, -41.3), (173.2, -43), (171.2, -44.5), (169.2, -46.6), (166.5, -46),
     (168.3, -44), (170.5, -43), (172, -41.5)],
]
# Inland seas cut out of the Eurasia ring
WATER = [
    [(28, 41.5), (28.5, 43.5), (30, 45.5), (33, 44.5), (35.5, 45.3), (37.5, 47), (39.5, 47), (39, 45),
     (41.5, 42), (39, 41), (35, 42), (31, 41.2)],
    [(47, 44.5), (49, 46.5), (51.5, 47), (53.5, 45.5), (51, 44.5), (52.7, 42), (54, 40.5), (53.5, 37.5),
     (51, 36.7), (49, 37.6), (49.5, 40.5), (47.5, 42.5)],
]

ORIGINS = {  # simulated attack sources
    "New York": (-74.0, 40.7), "Los Angeles": (-118.2, 34.0), "Chicago": (-87.6, 41.9),
    "Toronto": (-79.4, 43.7), "Mexico City": (-99.1, 19.4), "Bogota": (-74.1, 4.7),
    "Lima": (-77.0, -12.0), "Sao Paulo": (-46.6, -23.5), "Buenos Aires": (-58.4, -34.6),
    "London": (-0.1, 51.5), "Paris": (2.35, 48.9), "Amsterdam": (4.9, 52.4), "Frankfurt": (8.7, 50.1),
    "Stockholm": (18.0, 59.3), "Kyiv": (30.5, 50.45), "Moscow": (37.6, 55.75), "Istanbul": (29.0, 41.0),
    "Cairo": (31.2, 30.0), "Lagos": (3.4, 6.5), "Nairobi": (36.8, -1.3), "Johannesburg": (28.0, -26.2),
    "Tehran": (51.4, 35.7), "Dubai": (55.3, 25.2), "Mumbai": (72.9, 19.1), "Delhi": (77.2, 28.6),
    "Singapore": (103.8, 1.35), "Jakarta": (106.8, -6.2), "Ho Chi Minh City": (106.7, 10.8),
    "Hong Kong": (114.2, 22.3), "Shanghai": (121.5, 31.2), "Beijing": (116.4, 39.9),
    "Seoul": (127.0, 37.6), "Tokyo": (139.7, 35.7), "Sydney": (151.2, -33.9),
}
TARGETS = {  # where the lab's server is drawn
    "Baghdad": (44.4, 33.3), "Erbil": (44.0, 36.2), "Basra": (47.8, 30.5),
    "London": (-0.1, 51.5), "Frankfurt": (8.7, 50.1), "Singapore": (103.8, 1.35), "New York": (-74.0, 40.7),
}
CLASS_COLORS = {"dos": "#FFB65C", "port_scan": "#FF7B6B", "brute_force": "#F28FC6"}
OTHER_COLOR = "#E8C07A"

LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = -170.0, 180.0, -56.0, 80.0
STEP = 1.5  # degrees between dots


def _miller(lat):
    """Miller cylindrical y, so high latitudes are less stretched than Mercator."""
    lat = np.radians(np.asarray(lat, dtype=float))
    return 1.25 * np.log(np.tan(np.pi / 4 + 0.4 * lat))


_Y_TOP, _Y_BOTTOM = float(_miller(LAT_MAX)), float(_miller(LAT_MIN))
ASPECT = (LON_MAX - LON_MIN) / math.degrees(_Y_TOP - _Y_BOTTOM)


def project(lon, lat):
    """Longitude and latitude to 0..1 map coordinates (x right, y down)."""
    x = (np.asarray(lon, dtype=float) - LON_MIN) / (LON_MAX - LON_MIN)
    y = (_Y_TOP - _miller(lat)) / (_Y_TOP - _Y_BOTTOM)
    return x, y


def _inside(lons, lats, ring):
    """Even-odd ray casting for many points against one ring."""
    inside = np.zeros(lons.shape, dtype=bool)
    xs, ys = zip(*ring)
    n = len(ring)
    for i in range(n):
        x1, y1, x2, y2 = xs[i], ys[i], xs[(i + 1) % n], ys[(i + 1) % n]
        if y1 == y2:
            continue
        crosses = (y1 > lats) != (y2 > lats)
        x_at = x1 + (lats - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (lons < x_at)
    return inside


def _land_dots():
    lons, lats = np.meshgrid(np.arange(LON_MIN + STEP / 2, LON_MAX, STEP),
                             np.arange(LAT_MIN + STEP / 2, LAT_MAX, STEP))
    lons, lats = lons.ravel(), lats.ravel()
    land = np.zeros(lons.shape, dtype=bool)
    for ring in LAND:
        land |= _inside(lons, lats, ring)
    for ring in WATER:
        land &= ~_inside(lons, lats, ring)
    x, y = project(lons[land], lats[land])
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)]


DOTS = _land_dots()


def simulated_events(result, limit=1500):
    """One event per flagged packet: [origin index, class, row number, destination port]."""
    flagged = result[result["prediction"] != "normal"].head(limit)
    names = list(ORIGINS)
    events = []
    for row, (_, packet) in enumerate(flagged.iterrows()):
        index = int(packet.name) if str(packet.name).isdigit() else row
        src = int(packet["src_port"]) if str(packet["src_port"]).lstrip("-").isdigit() else 0
        origin = (index * 2654435761 + src * 40503) % len(names)  # fixed hash: same file, same map
        events.append([origin, str(packet["prediction"]), index + 2, int(packet["dst_port"])])
    return events


def render(result, target="Baghdad", height=460):
    """Self-contained HTML (canvas + script) for st.iframe."""
    events = simulated_events(result)
    counts = result["prediction"][result["prediction"] != "normal"].value_counts()
    ox, oy = project([lon for lon, _ in ORIGINS.values()], [lat for _, lat in ORIGINS.values()])
    tx, ty = project(*TARGETS[target])
    data = {
        "dots": DOTS, "aspect": ASPECT, "step": STEP / (LON_MAX - LON_MIN),
        "origins": [[name, round(float(x), 4), round(float(y), 4)] for name, x, y in zip(ORIGINS, ox, oy)],
        "target": [target, round(float(tx), 4), round(float(ty), 4)],
        "events": events,
        "classes": [[name, int(n), CLASS_COLORS.get(name, OTHER_COLOR)] for name, n in counts.items()],
        "total": int(counts.sum()),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")  # never closes the script tag
    return _TEMPLATE.replace("__DATA__", payload).replace("__HEIGHT__", str(height))


_TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root { --text:#ECF0F6; --muted:#A6AEBD; --faint:#7C8598; --line:rgba(236,240,246,.08); }
* { box-sizing:border-box; margin:0; }
html, body { background:transparent; color:var(--text); height:100%;
  font:15px/1.4 "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; }
.wrap { display:grid; grid-template-columns:1fr 272px; grid-template-rows:minmax(0,1fr); gap:16px; height:__HEIGHT__px; }
.map { position:relative; min-width:0; }
canvas { position:absolute; inset:0; width:100%; height:100%; }
.side { display:flex; flex-direction:column; gap:12px; min-width:0; min-height:0; overflow:hidden; }
.legend { display:grid; gap:8px; padding-bottom:12px; border-bottom:1px solid var(--line); }
.row { display:grid; grid-template-columns:10px 1fr auto; gap:8px; align-items:center; }
.dot { width:8px; height:8px; border-radius:50%; }
.mono { font-family:"Cascadia Mono",Consolas,ui-monospace,monospace; font-variant-numeric:tabular-nums; }
.n { color:var(--muted); }
.feedhead { display:flex; justify-content:space-between; align-items:center; color:var(--muted); font-size:13px; }
button { font:inherit; font-size:13px; color:var(--text); background:#1A2436; border:1px solid var(--line);
  border-radius:6px; padding:4px 12px; cursor:pointer; transition:background-color .15s cubic-bezier(.22,1,.36,1); }
button:hover { background:#22304A; }
button:focus-visible { outline:2px solid #50D5F2; outline-offset:2px; }
ol { list-style:none; padding:0; display:grid; align-content:start; gap:4px; overflow:hidden; flex:1 1 auto; min-height:0; }
li { display:grid; grid-template-columns:10px 1fr; gap:8px; align-items:start; padding:6px 0;
  border-bottom:1px solid var(--line); font-size:13px; animation:in .3s cubic-bezier(.22,1,.36,1) both; }
li .dot { margin-top:6px; }
li .what { color:var(--text); }
li .route { color:var(--muted); }
@keyframes in { from { opacity:0; transform:translateY(-6px); } to { opacity:1; transform:none; } }
@media (prefers-reduced-motion: reduce) { li { animation:none; } }
</style></head><body>
<div class="wrap">
  <div class="map"><canvas id="base"></canvas><canvas id="live"></canvas></div>
  <div class="side">
    <div class="legend" id="legend"></div>
    <div class="feedhead"><span id="progress" class="mono">ready</span><button id="toggle" type="button">Pause</button></div>
    <ol id="feed" aria-live="off"></ol>
  </div>
</div>
<script>
const D = __DATA__;
const colors = Object.fromEntries(D.classes.map(c => [c[0], c[2]]));
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const base = document.getElementById("base"), live = document.getElementById("live");
const bctx = base.getContext("2d"), ctx = live.getContext("2d");
let W = 0, H = 0, ox = 0, oy = 0, scale = 1;

document.getElementById("legend").innerHTML = D.classes.map(c =>
  `<div class="row"><span class="dot" style="background:${c[2]}"></span><span class="mono">${c[0]}</span>` +
  `<span class="mono n">${c[1].toLocaleString("en-US")}</span></div>`).join("") ||
  `<div class="n">No flagged packets in this capture</div>`;

function px(x, y) { return [ox + x * scale * D.aspect, oy + y * scale]; }

function layout() {
  const box = live.parentElement.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  W = box.width; H = box.height;
  for (const c of [base, live]) { c.width = W * dpr; c.height = H * dpr; c.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0); }
  scale = Math.min(H, W / D.aspect); ox = (W - scale * D.aspect) / 2; oy = (H - scale) / 2;
  drawBase();
}

function drawBase() {
  bctx.clearRect(0, 0, W, H);
  const r = Math.max(0.8, scale * D.aspect * D.step * 0.3);
  bctx.fillStyle = "rgba(166,174,189,.38)";
  for (const [x, y] of D.dots) { const [a, b] = px(x, y); bctx.beginPath(); bctx.arc(a, b, r, 0, 6.283); bctx.fill(); }
  bctx.fillStyle = "rgba(236,240,246,.55)";
  for (const o of D.origins) { const [a, b] = px(o[1], o[2]); bctx.beginPath(); bctx.arc(a, b, 2, 0, 6.283); bctx.fill(); }
  const [tx, ty] = px(D.target[1], D.target[2]);
  bctx.strokeStyle = "#ECF0F6"; bctx.lineWidth = 1.5;
  bctx.beginPath(); bctx.arc(tx, ty, 7, 0, 6.283); bctx.stroke();
  bctx.fillStyle = "#ECF0F6"; bctx.beginPath(); bctx.arc(tx, ty, 3, 0, 6.283); bctx.fill();
  bctx.font = '13px "Segoe UI Variable Text","Segoe UI",sans-serif';
  bctx.fillText(D.target[0] + " (target)", tx + 12, ty + 4);
}

function curve(e) {
  const o = D.origins[e[0]];
  const [x0, y0] = px(o[1], o[2]), [x1, y1] = px(D.target[1], D.target[2]);
  const d = Math.hypot(x1 - x0, y1 - y0);
  return { x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 - d * 0.32, d };
}
function at(c, t) {
  const u = 1 - t;
  return [u * u * c.x0 + 2 * u * t * c.cx + t * t * c.x1, u * u * c.y0 + 2 * u * t * c.cy + t * t * c.y1];
}
function stroke(c, t0, t1, color, alpha, width) {
  ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = width; ctx.beginPath();
  for (let i = 0; i <= 24; i++) { const [x, y] = at(c, t0 + (t1 - t0) * i / 24); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  ctx.stroke(); ctx.globalAlpha = 1;
}

const feed = document.getElementById("feed"), progress = document.getElementById("progress");
function addFeed(e) {
  const li = document.createElement("li");
  li.innerHTML = `<span class="dot" style="background:${colors[e[1]] || "#E8C07A"}"></span>` +
    `<span><span class="mono what">${e[1]}</span> <span class="mono route">row ${e[2]}, port ${e[3]}</span><br>` +
    `<span class="route">${D.origins[e[0]][0]} &rarr; ${D.target[0]}</span></span>`;
  feed.prepend(li);
  while (feed.children.length > 1 && feed.scrollHeight > feed.clientHeight + 1) feed.lastChild.remove();
}

function drawStatic() {  // reduced motion: every route at once, no animation
  ctx.clearRect(0, 0, W, H);
  for (const e of D.events.slice(0, 200)) stroke(curve(e), 0, 1, colors[e[1]] || "#E8C07A", .35, 1.2);
  feed.innerHTML = ""; D.events.slice(0, 6).reverse().forEach(addFeed);
  progress.textContent = `${D.total.toLocaleString("en-US")} flagged`;
}

let flights = [], next = 0, paused = false, last = 0, spawnClock = 0;
const SPAWN_MS = 450;
function frame(now) {
  const dt = Math.min(64, now - (last || now)); last = now;
  if (!paused && D.events.length) {
    spawnClock += dt;
    while (spawnClock >= SPAWN_MS) {
      spawnClock -= SPAWN_MS;
      const e = D.events[next % D.events.length]; next++;
      const c = curve(e);
      flights.push({ e, c, t: 0, dur: 700 + c.d * 2.2, hit: 0 });
      addFeed(e);
      progress.textContent = `event ${(((next - 1) % D.events.length) + 1).toLocaleString("en-US")} of ${D.events.length.toLocaleString("en-US")}`;
    }
    for (const f of flights) { if (f.t < 1) f.t = Math.min(1, f.t + dt / f.dur); else f.hit += dt; }
    flights = flights.filter(f => f.hit < 700);
  }
  ctx.clearRect(0, 0, W, H);
  for (const f of flights) {
    const color = colors[f.e[1]] || "#E8C07A";
    if (f.t < 1) {
      stroke(f.c, 0, f.t, color, .16, 1);
      stroke(f.c, Math.max(0, f.t - .22), f.t, color, .9, 1.8);
      const [x, y] = at(f.c, f.t);
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 2.6, 0, 6.283); ctx.fill();
    } else {
      const k = f.hit / 700;
      stroke(f.c, 0, 1, color, .16 * (1 - k), 1);
      ctx.strokeStyle = color; ctx.globalAlpha = 1 - k; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(f.c.x1, f.c.y1, 6 + k * 18, 0, 6.283); ctx.stroke(); ctx.globalAlpha = 1;
    }
  }
  requestAnimationFrame(frame);
}

const toggle = document.getElementById("toggle");
toggle.onclick = () => { paused = !paused; toggle.textContent = paused ? "Play" : "Pause"; };
new ResizeObserver(() => { layout(); if (reduce) drawStatic(); }).observe(live.parentElement);
layout();
if (!D.events.length) { progress.textContent = "nothing to replay"; toggle.disabled = true; }
else if (reduce) { toggle.style.display = "none"; drawStatic(); }
else requestAnimationFrame(frame);
</script></body></html>"""
