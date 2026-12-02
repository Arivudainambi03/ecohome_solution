import os
import unittest
from unittest.mock import patch

import api


class ChatClientConfigurationTests(unittest.TestCase):
    def create(self, **settings):
        with patch.dict(os.environ, settings, clear=True), \
                patch.object(api, "load_dotenv"), \
                patch.object(api, "ChatOpenAI") as client:
            api.create_llm()
        return client.call_args.kwargs

    def test_defaults_to_public_endpoint_and_default_model(self):
        kwargs = self.create(OPENAI_API_KEY="test-key")
        self.assertEqual(kwargs["model"], api.DEFAULT_CHAT_MODEL)
        self.assertIsNone(kwargs["base_url"])
        self.assertNotIn("default_query", kwargs)
        self.assertEqual(kwargs["timeout"], 60)

    def test_custom_openai_compatible_endpoint(self):
        kwargs = self.create(OPENAI_API_KEY="k", OPENAI_BASE_URL="https://llm.invalid/v1/",
                             OPENAI_CHAT_MODEL="my-model")
        self.assertEqual(kwargs["base_url"], "https://llm.invalid/v1")
        self.assertEqual(kwargs["model"], "my-model")

    def test_deployment_style_gateway_when_api_version_set(self):
        kwargs = self.create(OPENAI_API_KEY="k", OPENAI_BASE_URL="https://gateway.invalid/",
                             OPENAI_CHAT_MODEL="chat", OPENAI_API_VERSION="v1")
        self.assertEqual(kwargs["base_url"], "https://gateway.invalid/openai/deployments/chat")
        self.assertEqual(kwargs["default_query"], {"api-version": "v1"})

    def test_invalid_configuration_fails_explicitly(self):
        cases = [
            ({}, "OPENAI_API_KEY"),
            ({"OPENAI_API_KEY": "k", "OPENAI_API_VERSION": "v1"}, "OPENAI_BASE_URL"),
            ({"OPENAI_API_KEY": "k", "OPENAI_TIMEOUT_SECONDS": "soon"}, "integer"),
            ({"OPENAI_API_KEY": "k", "OPENAI_TIMEOUT_SECONDS": "0"}, "positive"),
        ]
        for settings, message in cases:
            with self.subTest(settings=settings), \
                    patch.dict(os.environ, settings, clear=True), patch.object(api, "load_dotenv"):
                with self.assertRaisesRegex(ValueError, message):
                    api.create_llm()

    def test_blank_model_override_is_rejected(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "k"}, clear=True), patch.object(api, "load_dotenv"):
            with self.assertRaisesRegex(ValueError, "blank"):
                api.create_llm(model=" ")


if __name__ == "__main__":
    unittest.main()
