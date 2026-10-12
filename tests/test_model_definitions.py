import unittest

from gta.model_definitions import resolve_model_api, validate_provider


class TestProviderValidation(unittest.TestCase):
    def test_validate_provider_returns_supported_provider(self) -> None:
        self.assertEqual(validate_provider("google"), "google")

    def test_validate_provider_rejects_unknown_provider(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid provider: unknown"):
            validate_provider("unknown")


class TestModelResolution(unittest.TestCase):
    def test_google_model_is_normalized_to_provider_format(self) -> None:
        self.assertEqual(
            resolve_model_api("gemini-2.5-flash", "google"),
            ("models/gemini-2.5-flash", "google"),
        )

    def test_google_model_with_prefix_is_unchanged(self) -> None:
        self.assertEqual(
            resolve_model_api("models/gemini-2.5-flash", "google"),
            ("models/gemini-2.5-flash", "google"),
        )


if __name__ == "__main__":
    unittest.main()
