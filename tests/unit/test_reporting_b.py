"""
Unit tests for the PruneQuest Unified Reporting Engine (UX Release B).
Tests offline report regeneration, Markdown formats, CSV candidate history,
and true non-dominated Pareto frontier computations.
"""

import os
import json
import tempfile
from prunequest.runs import RunManager
from prunequest.reporting import UnifiedReportGenerator
from tests.fixtures.runs import create_mock_run


def test_pareto_frontier_calculation():
    # Test true non-dominated frontier:
    # Point A: 1,000,000 params, 95% acc (baseline)
    # Point B: 900,000 params, 94.5% acc (accepted) -> non-dominated
    # Point C: 850,000 params, 93.0% acc (accepted) -> non-dominated
    # Point D: 850,000 params, 91.0% acc (dominated by C because same params but lower acc)
    # Point E: 900,000 params, 94.0% acc (dominated by B because same params but lower acc)

    records = [
        {"params_after": 1000000, "accuracy": 0.950, "status": "baseline"},
        {"params_after": 900000, "accuracy": 0.945, "status": "accepted"},
        {"params_after": 900000, "accuracy": 0.940, "status": "rejected"},
        {"params_after": 850000, "accuracy": 0.930, "status": "accepted"},
        {"params_after": 850000, "accuracy": 0.910, "status": "rejected"},
    ]

    pareto = UnifiedReportGenerator._compute_pareto_frontier(records)
    # Pareto set should contain Point A (1000k, 0.95), Point B (900k, 0.945), and Point C (850k, 0.930)
    assert len(pareto) == 3
    accuracies = [p["accuracy"] for p in pareto]
    assert 0.950 in accuracies
    assert 0.945 in accuracies
    assert 0.930 in accuracies
    # Dominated points must not appear
    assert 0.940 not in accuracies
    assert 0.910 not in accuracies


def test_events_fallback_survives_a_malformed_line():
    # A malformed events.jsonl line between two valid candidate events must
    # not hide the valid events that follow it (#50).
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "malformed_events_run")
        events_path = os.path.join(run_dir, "events.jsonl")

        accepted = {
            "event_type": "candidate_accepted",
            "payload": {"candidate_index": 1, "params_after": 950000, "accuracy": 0.895},
        }
        rejected = {
            "event_type": "candidate_rejected",
            "payload": {
                "candidate_index": 2,
                "params_after": 900000,
                "accuracy": 0.85,
                "reason": "below retention target",
            },
        }
        with open(events_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(accepted) + "\n")
            f.write('{"event_type": "candidate_accepted", "payload": {truncated\n')
            f.write(json.dumps(rejected) + "\n")

        run_details = RunManager.get_run(run_dir)
        records = UnifiedReportGenerator._extract_candidate_records(run_details)

        # Both valid candidates stay visible; only the malformed line is skipped.
        assert [r["iteration_id"] for r in records] == ["cand_1", "cand_2"]
        assert [r["status"] for r in records] == ["accepted", "rejected"]

        # Offline regeneration still completes with both candidates.
        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed_content = f.read()
        assert "`cand_1`" in detailed_content
        assert "`cand_2`" in detailed_content


def test_candidate_descriptions_cannot_split_report_table_rows():
    # A description carrying both a pipe and a line break must stay inside one
    # Markdown table cell instead of opening extra columns or splitting its row (#53).
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "markdown_escape_run")
        events_path = os.path.join(run_dir, "events.jsonl")
        with open(events_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "event_type": "candidate_accepted",
                "payload": {
                    "candidate_index": 1,
                    "params_after": 950000,
                    "accuracy": 0.895,
                    "action_type": "Prune MLP blocks | layers 2-4\nkeeping heads",
                },
            }) + "\n")

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)

        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed = f.read()
        row = next(line for line in detailed.splitlines() if "`cand_1`" in line)
        # The pipe is escaped and the line break becomes <br>.
        assert "Prune MLP blocks \\| layers 2-4<br>keeping heads" in row
        # Ignoring the escaped pipe, the candidate row still holds exactly six columns.
        cells = row.replace("\\|", "").split("|")
        assert len(cells) == 8

        # The CSV history keeps the original description text untouched.
        with open(reports["history_csv"], "r", encoding="utf-8") as f:
            csv_content = f.read()
        assert "Prune MLP blocks | layers 2-4\nkeeping heads" in csv_content


def test_offline_report_regeneration():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "report_regen_run", compression_pct=20.0, retention_pct=98.5)

        # Fixture records a checkpoint path but doesn't create the dir.
        os.makedirs(os.path.join(run_dir, "best"), exist_ok=True)

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)

        # Check generated artifacts
        assert os.path.exists(reports["summary"])
        assert os.path.exists(reports["detailed"])
        assert os.path.exists(reports["history_csv"])

        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()
        assert "PruneQuest — Optimization Summary" in summary_content
        assert "-20.00%" in summary_content
        assert "AutoModelForCausalLM.from_pretrained" in summary_content

        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed_content = f.read()
        assert "PruneQuest — Detailed Experiment Report" in detailed_content
        assert "Optimizer Efficiency Accounting" in detailed_content

        with open(reports["history_csv"], "r", encoding="utf-8") as f:
            csv_content = f.read()
        assert "iteration_id" in csv_content


def test_summary_omits_unavailable_checkpoint_loading() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "unavailable_checkpoint_run")

        run_details = RunManager.get_run(run_dir)
        assert run_details.best_checkpoint is None

        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()

        # Shouldn't show a placeholder path or loading instructions
        # when no checkpoint available
        assert "runs/.../best" not in summary_content
        assert "AutoModelForCausalLM.from_pretrained" not in summary_content
        assert "Best Validated Checkpoint" not in summary_content
        assert "**Status:** Not available" in summary_content


def test_summary_shows_unverified_checkpoint() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "unverified_checkpoint_run")

        checkpoint_path = os.path.join(run_dir, "best")
        os.makedirs(checkpoint_path, exist_ok=True)

        results_path = os.path.join(run_dir, "results.json")
        with open(results_path, "r", encoding="utf-8") as f:
            results_data = json.load(f)

        # Simulate available checkpoint that hasn't been verified
        results_data["reload_verified"] = False

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results_data, f, indent=2)

        run_details = RunManager.get_run(run_dir)

        assert run_details.best_checkpoint == checkpoint_path
        assert run_details.reload_verified is False

        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()

        # Still provide loading instructions without claiming verification.
        assert "NOT VERIFIED" in summary_content
        assert checkpoint_path in summary_content
        assert "AutoModelForCausalLM.from_pretrained" in summary_content
        assert "Best Validated Checkpoint" not in summary_content
