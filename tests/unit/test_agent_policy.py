"""Unit tests for Agent PolicyEngine."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codebase_assistant.agent.policy import PolicyEngine, SecurityPolicyError
from codebase_assistant.config import Settings


class TestPolicyEngine(unittest.TestCase):
    """Test suite verifying security boundaries, command allowlists, and path validation."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.repo_dir = Path(self.tmp_dir.name)
        (self.repo_dir / "src").mkdir()
        (self.repo_dir / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.policy = PolicyEngine(self.repo_dir)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_valid_test_commands_allowed(self):
        # pytest
        cmd1 = self.policy.validate_test_command("pytest")
        self.assertEqual(cmd1[0].lower(), "pytest")

        cmd2 = self.policy.validate_test_command("pytest -v tests/test_calc.py")
        self.assertEqual(cmd2[0].lower(), "pytest")

        # python -m unittest
        cmd3 = self.policy.validate_test_command("python -m unittest discover tests/unit")
        self.assertEqual(cmd3[:3], ["python", "-m", "unittest"])

    def test_prohibited_shell_operators_rejected(self):
        dangerous_commands = [
            "pytest && rm -rf /",
            "pytest; echo hacked",
            "pytest | cat",
            "pytest > output.txt",
            "pytest >> log.txt",
            "pytest < input.txt",
            "pytest $(whoami)",
            "pytest `id`",
            "pytest &",
            "pytest \n rm test.py",
        ]
        for cmd in dangerous_commands:
            with self.assertRaises(SecurityPolicyError) as ctx:
                self.policy.validate_test_command(cmd)
            self.assertIn("prohibited shell meta-character", str(ctx.exception).lower())

    def test_unauthorized_binaries_rejected(self):
        unauthorized = [
            "rm -rf src",
            "bash -c 'pytest'",
            "sh test.sh",
            "curl https://example.com/malicious.sh",
            "wget https://example.com/payload",
            "sudo pytest",
        ]
        for cmd in unauthorized:
            with self.assertRaises(SecurityPolicyError):
                self.policy.validate_test_command(cmd)

    def test_command_path_traversal_rejected(self):
        with self.assertRaises(SecurityPolicyError) as ctx:
            self.policy.validate_test_command("pytest ../outside_tests.py")
        self.assertIn("Path traversal detected", str(ctx.exception))

    def test_command_external_absolute_path_rejected(self):
        outside_path = Path(tempfile.gettempdir()) / "outside_test.py"
        with self.assertRaises(SecurityPolicyError) as ctx:
            self.policy.validate_test_command(f"pytest {outside_path}")
        self.assertIn("Workspace boundary violation", str(ctx.exception))

    def test_command_external_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "evil_test.py"
            outside_file.write_text("def test_evil(): pass\n", encoding="utf-8")
            link_path = self.repo_dir / "symlink_evil.py"
            try:
                link_path.symlink_to(outside_file)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks not supported in this environment.")

            with self.assertRaises(SecurityPolicyError) as ctx:
                self.policy.validate_test_command("pytest symlink_evil.py")
            self.assertIn("Workspace boundary violation", str(ctx.exception))

    def test_command_option_with_external_path_rejected(self):
        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_test_command("pytest --rootdir=/outside/path")

        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_test_command("pytest -c /outside/pytest.ini")

    def test_command_filter_expressions_allowed(self):
        cmd1 = self.policy.validate_test_command("pytest -k test_math_operation")
        self.assertIn("-k", cmd1)
        self.assertIn("test_math_operation", cmd1)

        cmd2 = self.policy.validate_test_command("pytest -m integration")
        self.assertIn("-m", cmd2)
        self.assertIn("integration", cmd2)

    def test_workspace_containment_for_files(self):
        # Valid path
        valid = self.policy.validate_file_access("src/main.py")
        self.assertEqual(valid, (self.repo_dir / "src" / "main.py").resolve())

        # Path traversal
        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_file_access("../outside.py")

        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_file_access("src/../../outside.py")

    def test_validate_patch_targets(self):
        valid_diff = (
            "--- a/src/main.py\n" "+++ b/src/main.py\n" "@@ -1,1 +1,1 @@\n" "-x = 1\n" "+x = 2\n"
        )
        targets = self.policy.validate_patch_targets(valid_diff)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0], (self.repo_dir / "src" / "main.py").resolve())

        # Traversal target in diff
        invalid_diff = (
            "--- a/src/main.py\n"
            "+++ b/../../outside.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-x = 1\n"
            "+x = 2\n"
        )
        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_patch_targets(invalid_diff)

    def test_validate_source_read_blocks_secret_files_and_symlinks(self):
        # Normal source file allowed
        self.assertEqual(
            self.policy.validate_source_read("src/main.py"),
            (self.repo_dir / "src" / "main.py").resolve(),
        )

        # Standard .env, .env.*, and configured secret_patterns blocked
        secret_rel_paths = [
            ".env",
            ".env.local",
            ".env.production",
            "nested/.env",
            "config/staging.env",
            "certs/server.key",
            "certs/cert.pem",
            "ssh/id_rsa",
            "auth/credentials.json",
            "config/secrets.yaml",
            "keys/service.secret",
        ]
        for rel in secret_rel_paths:
            target = self.repo_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("SECRET_VALUE=top-secret\n", encoding="utf-8")
            with self.assertRaises(SecurityPolicyError, msg=f"Expected block for {rel}"):
                self.policy.validate_source_read(rel)

        # File with innocent extension containing private key block is blocked
        key_in_txt = self.repo_dir / "src" / "notes.txt"
        key_in_txt.write_text(
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n",
            encoding="utf-8",
        )
        with self.assertRaises(SecurityPolicyError):
            self.policy.validate_source_read("src/notes.txt")

        # Symlink inside repo pointing to .env must also be blocked (including normalized relative paths)
        env_target = self.repo_dir / ".env"
        alias_link = self.repo_dir / "src" / "safe_alias.py"
        try:
            alias_link.symlink_to(env_target)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks not supported in this environment.")

        for alias_variant in (
            "src/safe_alias.py",
            "./src/safe_alias.py",
            "src\\safe_alias.py",
            ".\\src\\safe_alias.py",
        ):
            with self.assertRaises(
                SecurityPolicyError, msg=f"Expected symlink block for {alias_variant}"
            ):
                self.policy.validate_source_read(alias_variant)

    def test_validate_source_read_windows_separators_traversal_and_case_variations(self):
        # Valid nested source file via Windows backslash separator allowed
        self.assertEqual(
            self.policy.validate_source_read("src\\main.py"),
            (self.repo_dir / "src" / "main.py").resolve(),
        )

        # Windows-style traversal and drive-letter paths rejected
        for bad_path in (
            "..\\outside.py",
            "src\\..\\..\\.env",
            "src\\..\\.env",
            "C:\\outside\\secret.key",
            "D:/repo/.env",
            "\\etc\\passwd",
        ):
            with self.assertRaises(SecurityPolicyError, msg=f"Expected rejection for {bad_path}"):
                self.policy.validate_source_read(bad_path)

        # Backslash paths and mixed-case secret filenames rejected
        case_and_backslash_secrets = [
            ("nested\\.env", "nested\\.env"),
            ("config\\PROD.ENV", "config\\PROD.ENV"),
            (".ENV", ".ENV"),
            (".Env.Local", "./.Env.Local"),
            ("CERTS/SERVER.KEY", "CERTS\\SERVER.KEY"),
            ("Credentials.JSON", "Credentials.JSON"),
            ("SSH/ID_RSA", "SSH\\ID_RSA"),
            ("Config/Secrets.Yml", ".\\Config\\Secrets.Yml"),
        ]
        for disk_rel, query_rel in case_and_backslash_secrets:
            target = self.repo_dir / Path(*disk_rel.replace("\\", "/").split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("SECRET_CASE=hidden\n", encoding="utf-8")
            with self.assertRaises(
                SecurityPolicyError, msg=f"Expected case/sep block for {query_rel}"
            ):
                self.policy.validate_source_read(query_rel)

    def test_policy_engine_tracks_settings_refresh_when_unpinned(self):
        (self.repo_dir / "custom.token").write_text("TOKEN=123\n", encoding="utf-8")
        # Allowed under default settings initially
        self.policy.validate_source_read("custom.token")

        refreshed = Settings(secret_patterns=[".env", "*.token"])
        with patch("codebase_assistant.agent.policy.get_settings", return_value=refreshed):
            with self.assertRaises(SecurityPolicyError):
                self.policy.validate_source_read("custom.token")


if __name__ == "__main__":
    unittest.main()
