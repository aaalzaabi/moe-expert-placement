"""End-to-end: the dashboard's approval page drives the real planner API and database.

The page's HTTP transport is pointed at a FastAPI TestClient with its own temporary SQLite database, so each click
goes through the API routes, the Authoriser, the database transactions and the audit log, exactly as over the network.
"""
import logging
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from service.app import create_app
from service.settings import Settings, parse_tokens
from tests.helpers import ROOT

sys.path.insert(0, str(ROOT / "dashboard"))
import api_client  # noqa: E402  (the same module object the page imports)

logging.getLogger("streamlit").setLevel(logging.ERROR)
APP = str(ROOT / "dashboard" / "app.py")
OPERATOR, APPROVER, APPROVER2 = "op-token-0123456789", "ap-token-0123456789", "ap2-token-0123456789"


class DashboardAPICase(unittest.TestCase):
    settings_kw: dict = {}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        settings = Settings(database_url=f"sqlite:///{Path(self.tmp.name) / 'planner.db'}", log_level="ERROR",
                            **self.settings_kw).validate()
        self.api = TestClient(create_app(settings))
        self.saved = api_client.TRANSPORT

        def transport(method, url, headers, body):
            path = url.split("://", 1)[-1].split("/", 1)[-1]
            r = self.api.request(method, "/" + path, headers=headers, json=body)
            return r.status_code, r.json()

        api_client.TRANSPORT = transport
        self.at = AppTest.from_file(APP, default_timeout=120).run()
        self.at.switch_page("app_pages/approvals.py").run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])

    def tearDown(self):
        api_client.TRANSPORT = self.saved
        self.api.app.state.engine.dispose()
        self.tmp.cleanup()

    def click(self, key):
        self.at.button(key=key).click().run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])

    def submit(self, example):
        self.at.selectbox(key="ap_example").select(example).run()
        self.click("ap_submit")

    def use_token(self, token):
        self.at.text_input(key="ap_token").input(token).run()

    def audit(self):
        return [(e["event"], e["actor"]) for e in self.api.get("/audit").json()]

    def messages(self):
        return [m.value for m in list(self.at.success) + list(self.at.error)]


class TestApprovalPageWithoutAuthentication(DashboardAPICase):
    def test_submit_approve_apply_goes_through_the_api(self):
        self.at.text_input(key="ap_name").input("ayesha").run()
        self.submit("residency_1_initial")
        self.assertEqual(self.api.get("/proposals/1").json()["status"], "awaiting_approval")
        self.click("ap_approve_1")
        self.click("ap_apply_1")
        self.assertEqual(self.api.get("/plans/active").json()["id"], 1)
        self.assertEqual(self.audit(), [("proposal_created", "api"), ("approval_requested", "authoriser"),
                                        ("human_approved", "human:ayesha"), ("plan_activated", "api")])

    def test_buttons_need_a_name_when_authentication_is_off(self):
        self.submit("residency_1_initial")
        self.assertTrue(self.at.button(key="ap_approve_1").disabled)

    def test_deny_is_recorded(self):
        self.at.text_input(key="ap_name").input("ayesha").run()
        self.submit("residency_1_initial")
        self.click("ap_deny_1")
        self.assertEqual(self.api.get("/proposals/1").json()["status"], "denied")
        self.assertIn(("human_denied", "human:ayesha"), self.audit())


class TestApprovalPageWithAuthentication(DashboardAPICase):
    settings_kw = {"api_tokens": parse_tokens(f"{OPERATOR}:omar:operator,{APPROVER}:ayesha:approver,"
                                              f"{APPROVER2}:sara:approver")}

    def test_identity_comes_from_the_token(self):
        self.assertNotIn("ap_name", [t.key for t in self.at.text_input])   # no self-declared name field
        self.use_token(OPERATOR)
        self.submit("residency_1_initial")
        self.click("ap_approve_1")                         # operator: refused by the API
        self.assertTrue(any("403" in m for m in self.messages()), self.messages())
        self.use_token(APPROVER)
        self.click("ap_approve_1")
        self.use_token(OPERATOR)
        self.click("ap_apply_1")
        self.assertEqual(self.audit(), [("proposal_created", "user:omar"), ("approval_requested", "authoriser"),
                                        ("human_approved", "human:ayesha"), ("plan_activated", "user:omar")])

    def test_no_self_approval_from_the_dashboard(self):
        self.use_token(APPROVER)
        self.submit("residency_1_initial")
        self.click("ap_approve_1")
        self.assertTrue(any("cannot approve" in m for m in self.messages()), self.messages())
        self.assertEqual(self.api.get("/proposals/1").json()["status"], "awaiting_approval")

    def test_without_a_token_nothing_is_written(self):
        self.submit("residency_1_initial")
        self.assertTrue(any("401" in m for m in self.messages()), self.messages())
        self.assertEqual(self.api.get("/proposals").json(), [])


class TestApprovalPageWithoutAPI(unittest.TestCase):
    def test_unreachable_api_shows_a_clear_message(self):
        saved = api_client.TRANSPORT

        def down(*_):
            raise urllib.error.URLError("connection refused")

        api_client.TRANSPORT = down
        try:
            at = AppTest.from_file(APP, default_timeout=120).run()
            at.switch_page("app_pages/approvals.py").run()
            self.assertFalse(at.exception, [e.value for e in at.exception])
            self.assertTrue(any("cannot reach the planner API" in w.value for w in at.warning))
        finally:
            api_client.TRANSPORT = saved


if __name__ == "__main__":
    unittest.main()
