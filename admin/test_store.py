"""Synthetic rate cards and costs; no external provider operations."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from admin.store import Store, StoreError


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "ledger.sqlite")
        self.store = Store(self.path)
        self.now = datetime.now(timezone.utc)
        self.request = dict(capability="inference", model="Testmodel 1.0", revision="weights-abcd",
                            unit="million_tokens", input_qty=750000, output_qty=250000)
        self.policy()

    def policy(self, per_request_usd="10", monthly_usd="20", stopped=False):
        return self.store.set_policy(per_request_usd=per_request_usd, monthly_usd=monthly_usd,
                                     stopped=stopped)

    def service(self, key="fixture", **changes):
        doc = dict(id=key, label=f"Fixture {key}", capability="inference", model="Testmodel 1.0",
                   revision="weights-abcd", unit="million_tokens", price_in_usd="1",
                   price_out_usd="3", quoted_at=(self.now-timedelta(hours=1)).isoformat(),
                   expires_at=(self.now+timedelta(hours=2)).isoformat(), enabled=True,
                   verified=True, price_source="fixture rate card", evidence="fixture validation",
                   endpoint="http://localhost:8008/v1", suite_id="coding-v1", success_pct=80)
        return self.store.upsert_service(**(doc | changes))

    def test_seeded_routes_have_no_authority(self):
        state = self.store.snapshot()
        self.assertEqual({s["id"] for s in state["services"]}, {"tinker","fireworks","huggingface","openai-compatible"})
        self.assertTrue(all(not x["enabled"] and not x["verified"] for x in state["services"]))
        with self.assertRaisesRegex(StoreError, "No verified"):
            self.store.quote(**self.request)

    def test_deny_unpriced_stale_and_incompatible_routes(self):
        self.service("correct")
        invalid = [
            {"enabled":False}, {"verified":False}, {"evidence":""}, {"price_source":""},
            {"revision":"different"}, {"model":"other"}, {"capability":"train"},
            {"unit":"gpu_hour"}, {"expires_at":(self.now-timedelta(minutes=1)).isoformat()},
            {"quoted_at":(self.now+timedelta(minutes=1)).isoformat()},
            {"price_in_usd":None}, {"price_out_usd":None},
        ]
        for idx,changes in enumerate(invalid):
            route_id = f"cheap-{idx}"
            self.service(route_id,**({"price_in_usd":"0","price_out_usd":"0"}|changes))
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(StoreError,"No verified"):
                    self.store.reserve(request_id=route_id, **self.request, service_ids=[route_id])
                self.assertEqual(self.store.quote(**self.request)["service_id"],"correct")
        self.assertEqual(self.store.snapshot()["reservations"], [])

    def test_reject_endpoint_with_embedded_credentials(self):
        for url in ("https://user:password@localhost/v1", "https://localhost/v1?api_key=fixture"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(StoreError,"without credentials"):
                    self.service(endpoint=url)

    def test_compare_equal_suite_success_cost_and_threshold(self):
        self.service("low-price",price_in_usd=1,price_out_usd=1,success_pct=30)
        self.service("better",price_in_usd="1.50",price_out_usd="1.50",success_pct=90)
        self.service("no-score",price_in_usd=0,price_out_usd=0,success_pct=None)
        self.service("other-suite",price_in_usd=0,price_out_usd=0,suite_id="coding-v0",success_pct=100)
        candidates={"service_ids":["better","low-price"]}
        self.assertEqual(self.store.quote(**self.request,**candidates)["service_id"],"low-price")
        quote=self.store.quote(**self.request,suite_id="coding-v1",optimization="success_cost")
        self.assertEqual((quote["service_id"],quote["estimated_usd"],quote["objective_usd"]),
                         ("better","1.5","1.666667"))
        self.assertEqual(self.store.quote(**self.request,suite_id="coding-v1",min_success_pct=85)["service_id"],"better")
        with self.assertRaises(StoreError):
            self.store.quote(**self.request,suite_id="coding-v1",min_success_pct=99)
        with self.assertRaises(StoreError):
            self.store.quote(**self.request,optimization="success_cost")

    def test_price_rounds_up_and_unit_definitions(self):
        self.service(price_in_usd="0.000001")
        micro=self.store.quote(**(self.request|{"input_qty":1,"output_qty":0}))
        self.assertEqual(micro["estimated_usd"],"0.000001")
        self.service(unit="gpu_hour",price_in_usd="2",price_out_usd=None)
        gpu=self.request|{"unit":"gpu_hour","input_qty":"0.25","output_qty":0}
        self.assertEqual(self.store.quote(**gpu)["estimated_usd"],"0.5")
        with self.assertRaises(StoreError):
            self.store.quote(**(gpu|{"output_qty":1}))
        with self.assertRaises(StoreError):
            self.store.quote(**(self.request|{"output_qty":"1.2"}))

    def test_idempotent_lifecycle_and_persistent_snapshot(self):
        self.service()
        first=self.store.reserve(request_id="job",input_digest="workspaceA-question1",**self.request)
        self.assertTrue(first["newly_reserved"])
        self.assertEqual(first["reserved_usd"],"1.5")
        other=Store(self.path)
        repeat=other.reserve(request_id="job",input_digest="workspaceA-question1",**self.request)
        self.assertFalse(repeat["newly_reserved"])
        with self.assertRaises(StoreError):
            other.reserve(request_id="job",input_digest="different",**self.request)
        self.assertTrue(other.claim_dispatch(request_id="job")["newly_dispatched"])
        self.assertFalse(self.store.claim_dispatch(request_id="job")["newly_dispatched"])
        with self.assertRaises(StoreError):
            self.store.cancel(request_id="job")
        reply={"answer":"fixture completion"}
        settled=other.settle(request_id="job",actual_usd="1.25",response=reply)
        self.assertEqual(settled["response"],reply)
        self.assertEqual(self.store.settle(request_id="job",actual_usd="1.250",response=reply),settled)
        with self.assertRaises(StoreError):
            self.store.settle(request_id="job",actual_usd="1.24")
        state=self.store.snapshot()
        self.assertEqual(state["usage"]["reserved_usd"],"0")
        self.assertEqual(state["usage"]["spent_usd"],"1.25")
        self.assertNotIn("response",state["reservations"][0])

    def test_stop_per_call_monthly_and_overspend(self):
        self.service()
        for per,month,stop,err in [(4,4,True,"stopped"),(1,10,False,"Per-request"),(10,1,False,"Monthly")]:
            self.policy(per,month,stop)
            quote=self.store.quote(**self.request)
            self.assertFalse(quote["can_reserve"])
            with self.assertRaisesRegex(StoreError,err):
                self.store.reserve(request_id="failed",**self.request)
        self.policy()
        self.store.reserve(request_id="over",**self.request)
        self.store.claim_dispatch(request_id="over")
        over=self.store.settle(request_id="over",actual_usd=30)
        self.assertTrue(over["over_reservation"])
        state=self.store.snapshot()
        self.assertTrue(state["policy"]["stopped"])
        self.assertEqual(state["usage"]["spent_usd"],"30")
        self.assertEqual(state["usage"]["remaining_usd"],"0")

    def test_recheck_price_and_stop_before_claim(self):
        self.service()
        self.store.reserve(request_id="hold",**self.request)
        self.service(price_out_usd="4")
        with self.assertRaisesRegex(StoreError,"changed"):
            self.store.claim_dispatch(request_id="hold")
        self.service()
        self.policy(stopped=True)
        with self.assertRaisesRegex(StoreError,"stopped"):
            self.store.claim_dispatch(request_id="hold")
        self.store.cancel(request_id="hold")
        self.assertEqual(self.store.cancel(request_id="hold")["status"],"cancelled")
        self.assertEqual(self.store.snapshot()["usage"]["reserved_usd"],"0")

    def test_pending_carries_forward_then_charges_settlement_month(self):
        self.service(expires_at="2099-01-01T00:00:00Z")
        self.store.reserve(request_id="held",**self.request)
        with patch("admin.store._now",return_value="2090-01-01T00:00:00.000000+00:00"):
            self.assertEqual(self.store.snapshot()["usage"]["reserved_usd"],"1.5")
            self.store.settle(request_id="held",actual_usd="1")
            self.assertEqual(self.store.snapshot()["usage"]["spent_usd"],"1")
        with patch("admin.store._now",return_value="2090-02-01T00:00:00.000000+00:00"):
            self.assertEqual(self.store.snapshot()["usage"]["spent_usd"],"0")

    def test_concurrent_jobs_share_one_budget_and_one_dispatch(self):
        self.service()
        self.policy(2,2)
        workers=8
        barrier=threading.Barrier(workers)
        def reserve(index):
            barrier.wait()
            try:
                return self.store.reserve(request_id=str(index),**self.request)["request_id"]
            except StoreError as error:
                self.assertIn("Monthly budget",str(error))
                return None
        with ThreadPoolExecutor(workers) as pool:
            accepted=[result for result in pool.map(reserve,range(workers)) if result is not None]
        self.assertEqual(len(accepted),1)
        def claim(_):
            barrier.wait()
            return self.store.claim_dispatch(request_id=accepted[0])["newly_dispatched"]
        with ThreadPoolExecutor(workers) as pool:
            self.assertEqual(sum(pool.map(claim,range(workers))),1)
        self.assertEqual(self.store.snapshot()["usage"]["reserved_usd"],"1.5")


if __name__ == "__main__":
    unittest.main()
