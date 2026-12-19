"""Unit tests for 04-request-path/sim_processes.py."""
import argparse
import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import sim_processes as sp

DIR = Path(__file__).resolve().parent


def make_args(**overrides):
    defaults = {
        "tp": 1,
        "pp": 1,
        "pcp": 1,
        "dp": 1,
        "dp_local": None,
        "dp_start": 0,
        "dp_rank": 0,
        "nnodes": 1,
        "node_rank": 0,
        "api_server_count": None,
        "lb": "internal",
        "headless": False,
        "moe": False,
        "ep": False,
        "elastic_ep": False,
        "rust": False,
        "backend": None,
        "async_sched": True,
        "v1_runner": False,
        "multiproc": True,
        "prefix": "VLLM",
        "trace": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestResolve(unittest.TestCase):
    def test_single_gpu_default(self):
        r = sp.resolve(make_args())
        self.assertEqual(r["api"], 1)
        self.assertEqual(r["dp_local"], 1)
        self.assertFalse(r["coordinator"])
        self.assertFalse(r["follower"])
        self.assertEqual(r["client"], "AsyncMPClient")
        self.assertEqual(r["zmq"], "ipc://")
        self.assertEqual(r["world"], 1)
        self.assertEqual(r["local_world"], 1)
        self.assertEqual(r["backend"], "uni")
        self.assertEqual(r["output_rank"], 0)
        self.assertEqual(r["batch_queue"], 2)
        self.assertEqual(r["step_fn"], "step_with_batch_queue")
        self.assertEqual(r["warnings"], [])

    def test_tp_pp_pcp_world_and_output_rank(self):
        r_tp = sp.resolve(make_args(tp=4))
        self.assertEqual(r_tp["world"], 4)
        self.assertEqual(r_tp["local_world"], 4)
        self.assertEqual(r_tp["backend"], "mp")
        self.assertEqual(r_tp["output_rank"], 0)

        r_pp = sp.resolve(make_args(tp=2, pp=4))
        self.assertEqual(r_pp["world"], 8)
        self.assertEqual(r_pp["backend"], "mp")
        self.assertEqual(r_pp["output_rank"], 6)
        self.assertEqual(r_pp["batch_queue"], 5)  # async + MRV2 -> pp + 1

        r_pcp = sp.resolve(make_args(tp=4, pp=2, pcp=2))
        self.assertEqual(r_pcp["world"], 16)
        self.assertEqual(r_pcp["output_rank"], 8)

    def test_multinode_tp_pp_leader_and_follower(self):
        leader = sp.resolve(make_args(tp=4, pp=2, nnodes=2, node_rank=0))
        follower = sp.resolve(make_args(tp=4, pp=2, nnodes=2, node_rank=1))

        self.assertFalse(leader["follower"])
        self.assertEqual(leader["api"], 1)
        self.assertEqual(leader["world"], 8)
        self.assertEqual(leader["local_world"], 4)

        self.assertTrue(follower["follower"])
        self.assertEqual(follower["api"], 0)
        self.assertEqual(follower["local_world"], 4)
        self.assertIn("MultiprocExecutor", follower["mode"])

    def test_dp_load_balancing_modes_and_ipc_channels(self):
        internal = sp.resolve(make_args(dp=4, lb="internal"))
        self.assertEqual(internal["api"], 4)
        self.assertEqual(internal["dp_local"], 4)
        self.assertTrue(internal["coordinator"])
        self.assertTrue(internal["client"].startswith("DPLBAsyncMPClient"))
        self.assertEqual(internal["zmq"], "ipc://")
        self.assertEqual(internal["backend"], "mp")

        ext_dense = sp.resolve(make_args(dp=4, lb="external"))
        self.assertEqual(ext_dense["api"], 1)
        self.assertEqual(ext_dense["dp_local"], 1)
        self.assertFalse(ext_dense["coordinator"])
        self.assertTrue(ext_dense["client"].startswith("DPAsyncMPClient"))
        self.assertEqual(ext_dense["zmq"], "ipc://")

        ext_moe_r0 = sp.resolve(make_args(dp=8, lb="external", moe=True, dp_rank=0))
        ext_moe_r1 = sp.resolve(make_args(dp=8, lb="external", moe=True, dp_rank=1))
        self.assertTrue(ext_moe_r0["coordinator"])
        self.assertFalse(ext_moe_r1["coordinator"])

        hybrid_n0 = sp.resolve(make_args(dp=8, dp_local=4, dp_start=0, lb="hybrid", nnodes=2, node_rank=0))
        hybrid_n1 = sp.resolve(make_args(dp=8, dp_local=4, dp_start=4, lb="hybrid", nnodes=2, node_rank=1))
        self.assertEqual(hybrid_n0["api"], 4)
        self.assertTrue(hybrid_n0["zmq"].startswith("tcp://"))
        self.assertTrue(hybrid_n0["coordinator"])
        self.assertFalse(hybrid_n1["coordinator"])

        multi_port = sp.resolve(make_args(dp=4, lb="multi-port"))
        self.assertEqual(multi_port["api"], 1)
        self.assertEqual(multi_port["dp_local"], 4)
        self.assertTrue(multi_port["client"].startswith("DPAsyncMPClient"))
        self.assertIn("run_dp_supervisor", multi_port["mode"])

    def test_batch_queue_rules(self):
        sync_pp1 = sp.resolve(make_args(async_sched=False, pp=1))
        self.assertEqual(sync_pp1["batch_queue"], 1)
        self.assertEqual(sync_pp1["step_fn"], "step")

        sync_pp3 = sp.resolve(make_args(async_sched=False, pp=3))
        self.assertEqual(sync_pp3["batch_queue"], 3)
        self.assertEqual(sync_pp3["step_fn"], "step_with_batch_queue")

        v1_pp1 = sp.resolve(make_args(async_sched=True, v1_runner=True, pp=1))
        self.assertEqual(v1_pp1["batch_queue"], 2)

        v1_pp3 = sp.resolve(make_args(async_sched=True, v1_runner=True, pp=3))
        self.assertEqual(v1_pp3["batch_queue"], 3)

    def test_validation_warnings_and_flags(self):
        with self.assertRaises(SystemExit):
            sp.resolve(make_args(headless=True, api_server_count=2))

        headless = sp.resolve(make_args(headless=True))
        self.assertEqual(headless["api"], 0)
        self.assertIn("run_headless", headless["mode"])

        rust = sp.resolve(make_args(rust=True, api_server_count=4))
        self.assertEqual(rust["api"], 1)
        self.assertEqual(len(rust["warnings"]), 1)

        elastic = sp.resolve(make_args(elastic_ep=True, api_server_count=4))
        self.assertEqual(elastic["api"], 1)
        self.assertEqual(len(elastic["warnings"]), 1)

        buf = io.StringIO()
        a_no_mp = make_args(multiproc=False)
        with contextlib.redirect_stdout(buf):
            sp.resolve(a_no_mp)
        self.assertTrue(a_no_mp.multiproc)
        self.assertIn("VLLM_ENABLE_V1_MULTIPROCESSING=0", buf.getvalue())


class TestWorkerNamesAndOutput(unittest.TestCase):
    def test_worker_name_suffixes(self):
        self.assertEqual(sp.worker_name(1, 0, 1, 0, 1, 0, 1, 0, False, 0), "Worker")
        self.assertEqual(sp.worker_name(1, 0, 1, 0, 1, 0, 4, 2, False, 2), "Worker_TP2")
        self.assertEqual(
            sp.worker_name(4, 1, 2, 1, 2, 0, 2, 1, True, 9),
            "Worker_DP1_PP1_PCP0_TP1_EP9",
        )

    def test_show_process_and_channel_counts(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sp.show(make_args(tp=2, dp=2, lb="internal"))
        out = buf.getvalue()
        self.assertEqual(out.count("VLLM::APIServer_"), 2)
        self.assertEqual(out.count("VLLM::EngineCore_DP"), 2)
        self.assertEqual(out.count("VLLM::Worker_DP"), 4)
        self.assertIn("VLLM::DPCoordinator", out)
        self.assertIn("rpc_broadcast_mq = MessageQueue(n_reader=2, n_local_reader=2)", out)
        self.assertIn("ipc://", out)

        buf_f = io.StringIO()
        with contextlib.redirect_stdout(buf_f):
            sp.show(make_args(tp=4, pp=2, nnodes=2, node_rank=1))
        out_f = buf_f.getvalue()
        self.assertEqual(out_f.count("VLLM::Worker_PP1_TP"), 4)
        self.assertIn("output_rank", out_f)
        self.assertIn("ZMQ socket", out_f)


class TestCLI(unittest.TestCase):
    def _run_main(self, *args):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["sim_processes.py", *args]), contextlib.redirect_stdout(buf):
            sp.main()
        return buf.getvalue()

    def test_cli_combinations_exit_zero(self):
        self.assertIn("uni executor", self._run_main())
        self.assertIn("VLLM::Worker_TP1", self._run_main("--tp", "2"))
        self.assertNotIn("VLLM::DPCoordinator", self._run_main("--dp", "4", "--lb", "external"))
        self.assertIn("VLLM::DPCoordinator", self._run_main("--dp", "8", "--moe", "--lb", "external"))
        self.assertIn("tcp://", self._run_main("--dp", "8", "--lb", "hybrid", "--nnodes", "2"))
        self.assertIn("远端 reader", self._run_main("--tp", "4", "--pp", "2", "--nnodes", "2"))

        for args, expected in (
            (["--dp", "4"], "VLLM::DPCoordinator"),
            (["--trace"], "create_chat_completion"),
        ):
            res = subprocess.run(
                [sys.executable, str(DIR / "sim_processes.py"), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(expected, res.stdout)


if __name__ == "__main__":
    unittest.main()
