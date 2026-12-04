import sys
import unittest

sys.path.insert(0, "/app")
from config import read_port
from launch import command


class PortTests(unittest.TestCase):
    def test_read_zero(self):
        self.assertEqual(read_port({"port": 0}), 0)

    def test_launch_zero(self):
        self.assertEqual(command(0), ["server", "--port", "0"])

    def test_default(self):
        for data in ({}, {"port": None}):
            self.assertEqual(command(read_port(data)), ["server", "--port", "8080"])

    def test_regular_port(self):
        self.assertEqual(command(read_port({"port": 3001})), ["server", "--port", "3001"])

    def test_unspecified_launch_argument(self):
        self.assertEqual(command(None), ["server"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
