"""Isolated UTF-8 and one-shot creation checks with a mocked language server."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import agy_create


class CreateConversation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.queue = Path(temp.name).resolve()
        self.directory = self.queue / "intents"
        self.env = {
            "ANTIGRAVITY_CONVERSATION_ID": "12345678-1234-1234-1234-123456789abc",
            "ANTIGRAVITY_PROJECT_ID": "project-123",
            "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:45001",
            "ANTIGRAVITY_CSRF_TOKEN": "fixture_token_only",
        }
        self.cid = "22345678-1234-1234-1234-123456789abc"
        (self.queue / "role_models.json").write_text(
            '{"direction":"gemini-4-neon-medium","_note":"分级模型"}', encoding="utf-8-sig")
        self.body = agy_create.payload(self.queue, "direction", "模拟方向窗", "只答中文")

    def test_creates_once_with_explicit_model_and_project(self):
        response = Mock(status=200)
        response.read.return_value = json.dumps({"conversation": {"id": self.cid, "runState": "RUN_STATE_RUNNING"}})
        with patch.object(agy_create.http.client, "HTTPConnection") as http:
            connection = http.return_value
            connection.getresponse.return_value = response

            def check_intent(*args, **kwargs):
                self.assertTrue((self.directory / "one.intent.json").is_file())
                self.assertEqual(args, ("POST", agy_create.ENDPOINT))
                self.assertEqual(json.loads(kwargs["body"]), dict(self.body, projectId="project-123"))
                self.assertEqual(kwargs["headers"]["x-antigravity-csrf-token"], "fixture_token_only")

            connection.request.side_effect = check_intent
            result = agy_create.create(self.body, "direction", "one", self.directory, self.env)
            self.assertEqual(result["conversation_id"], self.cid)
            self.assertEqual(result["status"], "RUN_STATE_RUNNING")
            with self.assertRaisesRegex(ValueError, "already has a receipt"):
                agy_create.create(self.body, "direction", "one", self.directory, self.env)
            connection.request.assert_called_once()
        for artifact in self.directory.iterdir():
            self.assertNotIn("fixture_token_only", artifact.read_text(encoding="utf-8"))

    def test_failure_keeps_intent_and_cannot_retry(self):
        with patch.object(agy_create.http.client, "HTTPConnection") as http:
            http.return_value.getresponse.side_effect = TimeoutError("fixture_token_only")
            with self.assertRaisesRegex(ValueError, "requires reconciliation") as error:
                agy_create.create(self.body, "direction", "one", self.directory, self.env)
            self.assertNotIn("fixture_token_only", str(error.exception))
            self.assertFalse((self.directory / "one.receipt.json").exists())
            with self.assertRaisesRegex(ValueError, "intent already exists"):
                agy_create.create(self.body, "direction", "one", self.directory, self.env)
            http.return_value.request.assert_called_once()

    def test_rejects_missing_role_model_or_nonlocal_server_before_intent(self):
        (self.queue / "role_models.json").write_text('{"direction":""}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "explicit model"):
            agy_create.payload(self.queue, "direction", "模拟", "正文")
        with patch.object(agy_create.http.client, "HTTPConnection") as http:
            for address in ("https://127.0.0.1:1234", "127.0.0.1.example.test:1234", "0.0.0.0:1234"):
                with self.subTest(address=address), self.assertRaisesRegex(ValueError, "loopback"):
                    agy_create.create(self.body, "direction", "one", self.directory,
                                      dict(self.env, ANTIGRAVITY_LS_ADDRESS=address))
            with self.assertRaisesRegex(ValueError, "current Antigravity conversation"):
                agy_create.create(self.body, "direction", "one", self.directory,
                                  dict(self.env, ANTIGRAVITY_CONVERSATION_ID=""))
            http.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_default_intents_dir_uses_runtime_root_not_code_dir(self):
        from controller_paths import runtime_root

        code_dir = Path(agy_create.__file__).resolve().parent
        expected = runtime_root(code_dir) / "agy_create_intents"
        self.assertEqual(agy_create.INTENTS_DIR, expected)
        self.assertFalse(agy_create.INTENTS_DIR.is_relative_to(code_dir))

        prompt_p = self.queue / "prompt.md"
        prompt_p.write_text("只答中文", encoding="utf-8")
        seen = {}

        def fake_create(body, role, key, directory, env):
            seen["directory"] = directory
            return {"status": "created", "conversation_id": self.cid, "model_requested": body["model"]}

        with patch.object(agy_create, "QUEUE", self.queue), \
             patch.object(agy_create, "create", side_effect=fake_create):
            rc = agy_create.main(["--role", "direction", "--key", "k1", "--title", "模拟", "--prompt", str(prompt_p)])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["directory"], expected)
