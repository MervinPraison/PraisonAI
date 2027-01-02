"""Regression test: delete_older_than preserves undelivered LOST jobs with an origin."""

import unittest

from praisonaiagents.background.job_manager import (
    BackgroundJobManager,
    JobInfo,
    JobStatus,
)
from praisonaiagents.background.sqlite_store import SqliteBackgroundJobStore


class TestSqliteDeleteOlderThanLostJobs(unittest.TestCase):
    def test_undelivered_lost_with_origin_kept_until_delivered(self):
        store = SqliteBackgroundJobStore(":memory:")
        manager = BackgroundJobManager(store=store)
        try:
            origin = {"deliver": "origin", "chat_id": "chat-1"}
            store.upsert(
                JobInfo(
                    job_id="lost-with-origin",
                    status=JobStatus.RUNNING,
                    created_at=10.0,
                    started_at=11.0,
                    origin=origin,
                )
            )
            counts = manager.reconcile_on_start(redeliver=None)
            self.assertEqual(counts["lost"], 1)
            lost = store.get("lost-with-origin")
            self.assertIsNotNone(lost)
            self.assertEqual(lost.status, JobStatus.LOST)
            self.assertFalse(lost.delivered)
            self.assertIsNotNone(lost.completed_at)

            cutoff = lost.completed_at + 10.0
            self.assertEqual(store.delete_older_than(cutoff), 0)
            self.assertIsNotNone(store.get("lost-with-origin"))
            self.assertEqual(
                [job.job_id for job in store.list_unreconciled()],
                ["lost-with-origin"],
            )

            manager.cleanup_completed(max_age=-1)
            self.assertIsNotNone(store.get("lost-with-origin"))
            self.assertEqual(
                [job.job_id for job in store.list_unreconciled()],
                ["lost-with-origin"],
            )

            delivered = []
            restarted = BackgroundJobManager(store=store)
            try:
                counts = restarted.reconcile_on_start(redeliver=delivered.append)
                self.assertEqual(counts["redelivered"], 1)
                self.assertEqual(
                    [job.job_id for job in delivered],
                    ["lost-with-origin"],
                )
                self.assertEqual(delivered[0].status, JobStatus.LOST)
                self.assertTrue(store.get("lost-with-origin").delivered)

                self.assertEqual(store.delete_older_than(cutoff), 1)
                self.assertIsNone(store.get("lost-with-origin"))
            finally:
                restarted.shutdown()
        finally:
            manager.shutdown()
            store.close()

    def test_lost_job_without_origin_is_deleted(self):
        store = SqliteBackgroundJobStore(":memory:")
        try:
            store.upsert(
                JobInfo(
                    job_id="lost-no-origin",
                    status=JobStatus.LOST,
                    created_at=10.0,
                    started_at=11.0,
                    completed_at=20.0,
                    origin={},
                    delivered=False,
                )
            )
            self.assertEqual(store.list_unreconciled(), [])
            self.assertEqual(store.delete_older_than(30.0), 1)
            self.assertIsNone(store.get("lost-no-origin"))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
