import unittest

import numpy as np

from serein.inference.part_masks import select_sam_parts


class PartMaskTests(unittest.TestCase):
    def test_bumper_overlap_from_051723(self):
        # Reconstruct the measured areas and intersection without a model or photo.
        pixels = np.arange(186299)
        wide = ("SAM", "front bumper", .942, pixels < 186284)
        narrow = ("SAM", "front bumper", .480, pixels >= 54621)
        for items in ([wide, narrow], [narrow, wide]):
            winner, = select_sam_parts(items)
            self.assertIs(winner, wide)
        higher = ("SAM", "front bumper", .99, narrow[3])
        winner, = select_sam_parts([wide, higher])
        self.assertIs(winner, higher)

    def test_keep_distinct_instances_and_labels(self):
        grid = np.arange(100).reshape(10, 10)
        left = ("SAM", "headlight", .65, grid < 40)
        right = ("SAM", "headlight", .99, grid >= 60)
        other = ("SAM", "hood", .85, grid < 40)
        duplicate = ("SAM", "headlight", .65, grid < 35)
        result = select_sam_parts([left, right, duplicate, other])
        self.assertEqual(result, [left, right, other])
