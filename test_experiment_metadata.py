import unittest

from experiment_metadata import source_fingerprint


class ExperimentMetadataTests(unittest.TestCase):
    def test_source_fingerprint_is_a_sha256_digest(self):
        digest = source_fingerprint()

        self.assertEqual(len(digest), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in digest))


if __name__ == "__main__":
    unittest.main()
