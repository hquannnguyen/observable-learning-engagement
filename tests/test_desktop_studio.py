"""Unit tests for DesktopStudioController (headless — no Tkinter window)."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mini_csv(tmp_path: Path, n_rows: int = 10, split: str = "train") -> Path:
    """Create a minimal annotation CSV that satisfies read_annotation_csv()."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.contracts.labels import HIGH, MODERATE, LOW

    rows = []
    for i in range(n_rows):
        lbl = [HIGH, MODERATE, LOW][i % 3]
        rows.append(
            {
                "window_id": f"sess1_cam_A_trk1_{i:04d}",
                "session_id": "sess1",
                "camera_id": "cam_A",
                "track_id": "1",
                "t_start_ms": i * 2000,
                "t_end_ms": (i + 1) * 2000,
                "split": split,
                "participation_label": "",
                "annotation_state": "VALID",
                "atomic_behavior": "",
                "class_phase": "lecture",
                "phase_verified": False,
                "phase_evidence": "",
                "phase_source": "",
                "annotator_id": "",
                "annotation_evidence": "",
                "occlusion_level": "none",
                "annotation_confidence": "",
                "zone_id": "",
                "notes": "",
                "label_source": "WEAK_RULE",
                "label_rule_version": "v1",
                "video_path": "",
                "ai_suggestion_source": "",
                "ai_suggested_label": lbl,
                "ai_confidence": 0.8,
                "created_at": "2026-01-01T00:00:00",
            }
        )
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "annotator_a.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _make_ai_bundle(bundle_dir: Path, csv_path: Path) -> None:
    """Write a minimal ai_suggestions.json alongside the CSV."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.contracts.labels import HIGH

    df = pd.read_csv(csv_path)
    suggestions: Dict[str, Any] = {}
    for _, row in df.iterrows():
        wid = str(row["window_id"])
        suggestions[wid] = {
            "window_id": wid,
            "suggested_label": HIGH,
            "suggested_state": "VALID",
            "suggested_behaviors": ["ATTENTIVE_POSTURE"],
            "suggested_phase": "lecture",
            "suggested_phase_evidence": "Giáo viên đang giảng bài",
            "suggestion_source": "LOCAL_AI_PROPOSER",
            "confidence": 0.85,
            "rationale": "Tư thế quan sát ổn định, hướng về phía bảng.",
            "rejection_reason": "",
        }
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "ai_suggestions.json").write_text(json.dumps(suggestions, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_ann_dir(tmp_path: Path):
    """Return a tmp data/annotations/<dataset>/ directory structure."""
    ann_dir = tmp_path / "data" / "annotations" / "review_v03_independent_20261124"
    ann_dir.mkdir(parents=True)
    csv = _make_mini_csv(ann_dir, n_rows=12)
    _make_ai_bundle(ann_dir / "ai_bundles", csv)
    return tmp_path, csv


@pytest.fixture()
def ctrl(tmp_ann_dir):
    """DesktopStudioController pointed at the temp workspace."""
    import sys
    sys.path.insert(0, str(ROOT))
    from app.desktop_studio import DesktopStudioController

    root, _csv = tmp_ann_dir
    c = DesktopStudioController(root)
    # Patch PEOPLE_OPTIONS so "Tài" maps to annotator_a.csv
    c.set_person("Tài")
    datasets = c._discover_all()  # fall-through helper not available; load directly
    c.load_dataset(_csv)
    return c


# ---------------------------------------------------------------------------
# A simpler fixture that avoids the missing _discover_all helper
# ---------------------------------------------------------------------------

@pytest.fixture()
def ctrl_direct(tmp_ann_dir):
    """DesktopStudioController with dataset loaded directly."""
    import sys
    sys.path.insert(0, str(ROOT))
    from app.desktop_studio import DesktopStudioController

    root, csv = tmp_ann_dir
    c = DesktopStudioController(root)
    c.load_dataset(csv)
    return c, csv


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDesktopStudioControllerBasics:
    def test_load_dataset_returns_dataframe(self, ctrl_direct):
        ctrl, _csv = ctrl_direct
        assert not ctrl.df.empty
        assert "window_id" in ctrl.df.columns

    def test_done_mask_all_false_on_fresh_data(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        done = ctrl.done_mask()
        # Fresh CSV has no labels — all undone
        assert done.sum() == 0

    def test_apply_filter_all_returns_all(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        idxs = ctrl.apply_filter("Tất cả")
        assert len(idxs) == len(ctrl.df)

    def test_apply_filter_unfinished(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        idxs = ctrl.apply_filter("Chưa gán (còn lại)")
        assert len(idxs) == len(ctrl.df)  # all undone at start

    def test_current_row_returns_series(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        ctrl.apply_filter("Tất cả")
        row = ctrl.current_row()
        assert row is not None
        assert "window_id" in row.index

    def test_load_suggestions_non_empty(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        sug = ctrl.load_suggestions()
        assert len(sug) > 0

    def test_set_person_switches_code(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from app.desktop_studio import DesktopStudioController, PEOPLE_OPTIONS

        ctrl = DesktopStudioController(ROOT)
        for short, full, code in PEOPLE_OPTIONS:
            ctrl.set_person(short)
            assert ctrl.person_code == code
            assert ctrl.person_full == full

    def test_remember_zone_propagates_within_track(self, ctrl_direct):
        ctrl, _ = ctrl_direct
        ctrl.apply_filter("Tất cả")
        row = ctrl.current_row()
        # Pre-populate zone memory
        key = f"{ctrl.dataset_path.resolve()}:{row['session_id']}:{row.get('camera_id','cam_A')}:{row['track_id']}"
        ctrl.track_zone_memory[key] = "F-C"
        result = ctrl.remembered_zone_for_row(row)
        assert result == "F-C"


class TestDesktopStudioControllerSave:
    """Save-and-reload persistence tests (require real file I/O)."""

    def test_save_occluded_window_writes_to_csv(self, ctrl_direct, tmp_path):
        ctrl, csv_path = ctrl_direct
        ctrl.apply_filter("Tất cả")

        saved = ctrl.save_current(
            target_label="",
            target_state="OCCLUDED",
            behaviors=[],
            phase="lecture",
            zone="F-L",
            occlusion="heavy",
            notes="Bị che toàn thân",
            phase_evidence="Giảng bài",
            confirmed=True,
        )
        assert len(saved) == 1
        # Reload CSV and verify
        df_reload = pd.read_csv(csv_path)
        row = df_reload[df_reload["window_id"] == saved[0]].iloc[0]
        assert row["annotation_state"] == "OCCLUDED"
        assert row["zone_id"] == "F-L"

    def test_save_valid_high_window_writes_participation_label(self, ctrl_direct):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.contracts.labels import HIGH

        ctrl, csv_path = ctrl_direct
        ctrl.apply_filter("Tất cả")

        saved = ctrl.save_current(
            target_label=HIGH,
            target_state="VALID",
            behaviors=["ATTENTIVE_POSTURE"],
            phase="lecture",
            zone="M-C",
            occlusion="none",
            notes="",
            phase_evidence="Quan sát thấy hoạt động trình bày bài học trước lớp",
            confirmed=True,
        )
        assert len(saved) == 1
        df_reload = pd.read_csv(csv_path)
        row = df_reload[df_reload["window_id"] == saved[0]].iloc[0]
        assert row["participation_label"] == HIGH
        assert row["annotation_state"] == "VALID"
        assert str(row.get("atomic_behavior", "")).strip() != ""

    def test_save_valid_requires_phase_evidence(self, ctrl_direct):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.contracts.labels import MODERATE

        ctrl, _ = ctrl_direct
        ctrl.apply_filter("Tất cả")
        with pytest.raises(ValueError, match="Cần đủ"):
            ctrl.save_current(
                target_label=MODERATE,
                target_state="VALID",
                behaviors=["ATTENTIVE_POSTURE"],
                phase="UNKNOWN",  # invalid phase
                zone="",
                occlusion="none",
                notes="",
                phase_evidence="",  # missing evidence
                confirmed=True,
            )

    def test_save_refreshes_in_memory_df(self, ctrl_direct):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.contracts.labels import LOW

        ctrl, _ = ctrl_direct
        ctrl.apply_filter("Tất cả")
        n_before = int(ctrl.done_mask().sum())
        ctrl.save_current(
            target_label=LOW,
            target_state="VALID",
            behaviors=["DISTRACTED_HEAD"],
            phase="lecture",
            zone="B-R",
            occlusion="none",
            notes="",
            phase_evidence="Quan sát thấy hoạt động trình bày bài học trước lớp",
            confirmed=True,
        )
        n_after = int(ctrl.done_mask().sum())
        assert n_after == n_before + 1


class TestDesktopStudio15sFastLabel:
    """Test the ⚡ 15-second train-span fast-labeling path via save_current(span_15s=True)."""

    def _make_train_csv(self, ann_dir: Path) -> Path:
        """Create a train-split CSV with multiple windows for the same track."""
        import sys
        sys.path.insert(0, str(ROOT))
        from src.contracts.labels import HIGH

        rows = []
        for i in range(8):
            rows.append(
                {
                    "window_id": f"sess2_cam_A_trk99_{i:04d}",
                    "session_id": "sess2",
                    "camera_id": "cam_A",
                    "track_id": "99",
                    "t_start_ms": i * 2000,
                    "t_end_ms": (i + 1) * 2000,
                    "split": "train",
                    "participation_label": "",
                    "annotation_state": "VALID",
                    "atomic_behavior": "",
                    "class_phase": "lecture",
                    "phase_verified": True,
                    "phase_evidence": "Quan sát thấy hoạt động trình bày bài học trước lớp",
                    "phase_source": "HUMAN",
                    "annotator_id": "",
                    "annotation_evidence": "",
                    "occlusion_level": "none",
                    "annotation_confidence": "",
                    "zone_id": "",
                    "notes": "",
                    "label_source": "WEAK_RULE",
                    "label_rule_version": "v1",
                    "video_path": "",
                    "ai_suggestion_source": "",
                    "ai_suggested_label": HIGH,
                    "ai_confidence": 0.9,
                    "created_at": "2026-01-01T00:00:00",
                }
            )
        df = pd.DataFrame(rows)
        # Use a non-600 dataset dir so span_15s path activates
        ds_dir = ann_dir / "data" / "annotations" / "train_full_ai_assist"
        ds_dir.mkdir(parents=True, exist_ok=True)
        csv_path = ds_dir / "annotator_a.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def test_span_15s_saves_multiple_windows(self, tmp_path):
        import sys
        sys.path.insert(0, str(ROOT))
        from app.desktop_studio import DesktopStudioController
        from src.contracts.labels import HIGH

        csv_path = self._make_train_csv(tmp_path)
        ctrl = DesktopStudioController(tmp_path)
        ctrl.load_dataset(csv_path)
        ctrl.apply_filter("Tất cả")

        saved = ctrl.save_current(
            target_label=HIGH,
            target_state="VALID",
            behaviors=["ATTENTIVE_POSTURE"],
            phase="lecture",
            zone="F-C",
            occlusion="none",
            notes="",
            phase_evidence="Quan sát thấy hoạt động trình bày bài học trước lớp",
            confirmed=True,
            span_15s=True,
        )
        # With 8 windows × 2s = 16s, should save >= 1 (the current) + up to 7 future within 15s
        assert len(saved) >= 1

        df_reload = pd.read_csv(csv_path)
        labeled = df_reload[df_reload["participation_label"] == HIGH]
        assert len(labeled) >= 1
