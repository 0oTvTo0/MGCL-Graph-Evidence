import unittest

from agent.demo import retrieve, verify


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.g = {"arcs": [[1, 0], [0, 1], [0, 0]], "left": [2, 3], "right": [3, 4]}

    def test_reverse_different_layer(self):
        self.assertFalse(verify(self.g, "mutual"))
        self.assertTrue(verify(self.g, "overlap"))

    def test_only_one_layer(self):
        self.g["arcs"] = [[0, 0], [1, 1], [0, 0]]
        self.assertTrue(verify(self.g, "mutual"))
        self.assertFalse(verify(self.g, "overlap"))

    def test_common(self):
        self.assertTrue(verify(self.g, "common"))
        self.g["right"] = []
        self.assertFalse(verify(self.g, "common"))

    def test_bad_operation(self):
        with self.assertRaises(ValueError):
            retrieve(self.g, "unknown")


if __name__ == "__main__":
    unittest.main()
