"""Lossless storage and readers on tiny fixtures, never real imaging data."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

from vtclip._storage import save_npz, validate_archive, write_html, figure_formats, using_policy
from vtclip.storage_audit import inventory, cleanup_candidates
from vtclip._denoised_experiments import fit_full_models, method_transform
from vtclip.movie_variety import selection_configs, validate_completed_selection


def settings(root, **kw):
    file = root / "storage.json"
    file.write_text(json.dumps({"compress_npz": True, "html_images": "linked", "extra_figure_formats": [], **kw}))
    return file


def equal_archives(a, b):
    # Compare NPY member bytes, not only floating-point equality: this covers
    # signed zero, NaN payloads, endian, shape, order and dtype/header metadata.
    with zipfile.ZipFile(a) as old, zipfile.ZipFile(b) as new:
        assert old.namelist() == new.namelist()
        for key in old.namelist():
            assert old.read(key) == new.read(key), key


class StorageTests(unittest.TestCase):
    def test_bitwise_roundtrip_metadata_and_old_numpy_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = np.array([0x7ff8000000000001, 0x8000000000000000, 0x7ff0000000000000], dtype=np.uint64).view(np.float64)
            fields = dict(response=np.asfortranarray(np.arange(48., dtype=">f8").reshape(8, 6)), specials=values,
                          valid=np.array([True, False]), participant_id=np.array(["sub-α", "sub-002"]),
                          movie=np.array(["run01/clip_a", "run04/clip_b"]), calibration_fraction=np.array(1.),
                          features=np.arange(6, dtype=np.int32))
            old, new = root / "old.npz", root / "new.npz"
            np.savez(old, **fields)
            with using_policy(settings(root)): save_npz(new, **fields)
            equal_archives(old, new)
            validate_archive(new, fields)
            with np.load(new, allow_pickle=False) as f:
                self.assertEqual(f["response"].dtype.str, ">f8")
                self.assertEqual(f["response"].shape, (8, 6))
                np.testing.assert_array_equal(f["specials"].view(np.uint64), values.view(np.uint64))
            with zipfile.ZipFile(new) as f: self.assertTrue(all(i.compress_type == zipfile.ZIP_DEFLATED for i in f.infolist()))

    def test_failed_write_preserves_old_archive_and_hardlink_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "model.npz"
            np.savez(old, W=np.eye(4))
            alias = root / "baseline.npz"
            os.link(old, alias)
            original = old.read_bytes()
            def broken(stream, **kw):
                stream.write(b"partial")
                raise OSError("synthetic disk failure")
            with using_policy(settings(root)), patch("numpy.savez_compressed", side_effect=broken):
                with self.assertRaises(OSError): save_npz(old, W=np.zeros((4, 4)))
            self.assertEqual(old.read_bytes(), original)
            self.assertEqual(alias.read_bytes(), original)
            self.assertFalse(list(root.glob(".vtclip-tmp-*")))
            with using_policy(settings(root)): save_npz(old, W=np.zeros((4, 4)))
            self.assertEqual(alias.read_bytes(), original)
            with np.load(old) as f: np.testing.assert_array_equal(f["W"], np.zeros((4, 4)))

    def test_atomic_writes_respect_normal_creation_and_existing_permissions(self):
        import stat
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal, atomic = root / "normal.npz", root / "atomic.npz"
            np.savez(normal, W=np.eye(2))
            with using_policy(settings(root)):
                save_npz(atomic, W=np.eye(2))
                self.assertEqual(stat.S_IMODE(normal.stat().st_mode), stat.S_IMODE(atomic.stat().st_mode))
                atomic.chmod(0o640)
                save_npz(atomic, W=np.ones((2, 2)))
                self.assertEqual(stat.S_IMODE(atomic.stat().st_mode), 0o640)

    def test_missing_partial_and_wrong_member_archives_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "partial.npz"
            file.write_bytes(b"PK\x03\x04truncated")
            with self.assertRaises(zipfile.BadZipFile): validate_archive(file)
            np.savez(file, wrong=np.ones(2))
            with self.assertRaises(ValueError): validate_archive(file, ["responses"])
            with self.assertRaises(FileNotFoundError): validate_archive(root / "missing.npz")

    def test_policy_changes_are_not_silently_cached_and_legacy_format_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = settings(root)
            with using_policy(profile):
                self.assertEqual(figure_formats("png", ["pdf"]), ["png"])
                settings(root, compress_npz=False, html_images="embedded", extra_figure_formats=["pdf", "svg"])
                save_npz(root / "legacy.npz", W=np.eye(3))
                self.assertEqual(figure_formats("png", ["pdf"]), ["png", "pdf"])
            with zipfile.ZipFile(root / "legacy.npz") as f: self.assertTrue(all(i.compress_type == zipfile.ZIP_STORED for i in f.infolist()))

    def test_native_fits_and_existing_application_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(6)
            ids = ["r1", "r2", "r3", "v1"]
            np.savez(root / "denoised_training.npz", cache_role=np.array("training_runs_01_02_only"),
                     reference_ids=np.array(ids[:3]), evaluation_ids=np.array(ids[3:]), **{"X_" + s: rng.normal(size=(45, 6)) for s in ids})
            e = {"conditions": ["denoised"], "gpa_iterations": 3, "srm_dimensions": [2]}
            with patch("vtclip._denoised_experiments.save_npz", side_effect=np.savez):
                fit_full_models(e, root, root / "old")
            with using_policy(settings(root)):
                fit_full_models(e, root, root / "new")
            query = rng.normal(size=(7, 6))
            for method in ["GPA", "HA", "HA_rigid", "PCA_K2"]:
                equal_archives(root / "old/denoised" / (method + ".npz"), root / "new/denoised" / (method + ".npz"))
                np.testing.assert_array_equal(method_transform(query, "v1", method, root / "old", "denoised"),
                                              method_transform(query, "v1", method, root / "new", "denoised"))
            # Existing SRM/ProMises readers likewise accept the same NPZ member contract.
            model = root / "new/denoised"
            (model / "srm").mkdir()
            with using_policy(settings(root)):
                save_npz(model / "srm/K2.npz", W_v1=np.eye(6)[:, :2])
                save_npz(model / "ProMises.npz", P_v1=np.eye(6), mu_in_v1=np.zeros(6), mu_out_v1=np.zeros(6))
            np.testing.assert_array_equal(method_transform(query, "v1", "SRM_K2", root / "new", "denoised"), query[:, :2])
            np.testing.assert_array_equal(method_transform(query, "v1", "ProMises", root / "new", "denoised"), query)

    def test_linked_images_display_deduplicate_and_invalidate_without_deletion(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.image import imsave, imread
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = io.BytesIO()
            imsave(stream, np.ones((2, 2, 4)), format="png")
            payload = stream.getvalue()
            uri = "data:image/png;base64," + base64.b64encode(payload).decode()
            document = '<p>QC warning: retained unchanged</p><img src="' + uri + '"><img src="' + uri + '">'
            with using_policy(settings(root)):
                write_html(root / "report.html", document)
                assets = list((root / "report_assets").glob("*.png"))
                self.assertEqual(len(assets), 1)
                self.assertEqual(assets[0].read_bytes(), payload)
                self.assertEqual(imread(assets[0]).shape, (2, 2, 4))
                before = assets[0].stat().st_mtime_ns
                write_html(root / "report.html", document)
                self.assertEqual(assets[0].stat().st_mtime_ns, before)
                self.assertNotIn("base64", (root / "report.html").read_text())
                self.assertIn("QC warning", (root / "report.html").read_text())
                write_html(root / "report.html", "<p>No images now</p>")
            report = inventory(root)
            candidates = cleanup_candidates(report)
            self.assertIn(str(assets[0].relative_to(root)), [x["path"] for x in candidates["candidates"]])
            self.assertTrue(assets[0].is_file())
            with using_policy(settings(root, html_images="embedded")):
                write_html(root / "embedded.html", document)
            self.assertEqual((root / "embedded.html").read_text(), document)

    def test_inventory_deduplicates_inodes_and_protects_arrays_from_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs/run/cache").mkdir(parents=True)
            source = root / "outputs/run/cache/denoised_movies.npz"
            np.savez(source, responses=np.eye(3))
            os.link(source, root / "alias.npz")
            (root / ".DS_Store").write_bytes(b"metadata")
            report = inventory(root)
            self.assertEqual(report["totals"]["logical_bytes"] - report["totals"]["unique_inode_bytes"], source.stat().st_size)
            candidates = cleanup_candidates(report)["candidates"]
            self.assertEqual([x["path"] for x in candidates], [".DS_Store"])
            self.assertTrue(source.is_file())

    def test_completed_selection_requires_retained_files_and_matching_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = {"id": "clips-1/selection-000", "calibration_indices": [1, 2], "model_seed": 42}
            base, extended = {"srm_dimensions": [2]}, {"promises": {}}
            b, e = selection_configs(base, extended, root)
            (root / "selection.json").write_text(json.dumps(selection))
            (root / "complete.json").write_text(json.dumps({"status": "complete", "selection_id": selection["id"]}))
            (root / "evaluation").mkdir()
            (root / "evaluation/vt_manifest.json").write_text(json.dumps({"status": "complete", "configuration": e, "participant_split": "validation"}))
            for hemi in ["L", "R"]:
                cache = root / "cache/fraction-1" / hemi
                evaluation = root / "evaluation" / hemi
                cache.mkdir(parents=True); evaluation.mkdir()
                np.savez(cache / "denoised_training.npz", X=np.eye(3))
                np.savez(cache / "normalization.npz", mean=np.zeros(3))
                np.save(cache / "common_training_valid.npy", np.ones(3, bool))
                (cache / "manifest.json").write_text(json.dumps({"status": "complete", "configuration": b, "calibration_fraction": 1}))
                (evaluation / "manifest.json").write_text(json.dumps({"status": "complete"}))
                for file in ["participant_metrics.csv", "evaluation_coverage.csv", "bsc_predictions.csv.gz", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"]:
                    (evaluation / file).write_text("tiny fixture\n")
            validate_completed_selection(root, selection, base, extended, {"prune_completed_selection": True})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                validate_completed_selection(root, selection, {**base, "seed": 8}, extended, {"prune_completed_selection": True})
            (root / "evaluation/R/participant_metrics.csv").unlink()
            with self.assertRaisesRegex(ValueError, "Missing/partial"):
                validate_completed_selection(root, selection, base, extended, {"prune_completed_selection": True})
            with self.assertRaisesRegex(ValueError, "indices/seed"):
                validate_completed_selection(root, {**selection, "model_seed": 4}, base, extended, {"prune_completed_selection": True})


if __name__ == "__main__":
    unittest.main()
