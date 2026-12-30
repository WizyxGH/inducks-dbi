"""Unit tests for inducks_dbi.isv, inducks_dbi.identify, and inducks_dbi.identify_worker."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inducks_dbi.identify import identify_name, identify_names
from inducks_dbi.identify_worker import handle_command
from inducks_dbi.isv import issue_by_code, single_issue_of


def _write_fixture_isv(root: Path) -> None:
    (root / "inducks_country.isv").write_text(
        "countrycode^countryname^\nfr^France^\n",
        encoding="utf-8",
    )
    (root / "inducks_publication.isv").write_text(
        "publicationcode^countrycode^title^\n"
        "fr/JM^fr^Le Journal de Mickey^\n"
        "fr/ARS^fr^Albums roses^\n"
        "fr/MTS^fr^Mickey à travers les siècles^\n",
        encoding="utf-8",
    )
    (root / "inducks_issue.isv").write_text(
        "issuecode^publicationcode^issuenumber^title^oldestdate^pages^fullyindexed^\n"
        "fr/JM 3560^fr/JM^3560^^2020-09-09^68^Y^\n"
        "fr/ARS 67-05^fr/ARS^67-05^Donald roi de la citronnade^1967-05^20^Y^\n"
        "fr/ARS 67-04^fr/ARS^67-04^Donald suit une piste^1967-04^20^Y^\n"
        "fr/MTS   1^fr/MTS^1^Tome 1^1970-01^128^Y^\n",
        encoding="utf-8",
    )
    (root / "inducks_entry.isv").write_text(
        "entrycode^issuecode^storyversioncode^title^position^\n"
        "fr/JM 3560a^fr/JM 3560^I TL 1-1^Couverture^a^\n",
        encoding="utf-8",
    )
    (root / "inducks_storyversion.isv").write_text(
        "storyversioncode^storycode^entirepages^\n"
        "I TL 1-1^I TL 1-1^12^\n",
        encoding="utf-8",
    )


class IdentifyTests(unittest.TestCase):
    def test_identify_and_worker_with_isv_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_fixture_isv(tmp_dir)
            with mock.patch.dict(os.environ, {"INDUCKS_DATA_DIR": str(tmp_dir)}):
                r_jm = identify_name("Le Journal de Mickey N°3560", preferred_country="fr")
                self.assertTrue(r_jm["isCertified"])
                self.assertEqual(r_jm["issueCode"], "fr/JM 3560")

                r_citron = identify_name("1962 Donald roi de la citronnade (éd 1967-2)", preferred_country="fr")
                self.assertTrue(r_citron["isCertified"])
                self.assertEqual(r_citron["issueCode"], "fr/ARS 67-05")
                self.assertEqual(r_citron["confidence"], "issue_title_exact")

                r_mts = identify_name("Mickey à travers les Siecles", preferred_country="fr")
                self.assertFalse(r_mts["isCertified"])
                self.assertEqual((r_mts.get("hint") or {}).get("publicationCode"), "fr/MTS")

                self.assertIsNotNone(issue_by_code("fr/MTS 1"))
                self.assertEqual(single_issue_of("fr/MTS")["issueCode"], "fr/MTS   1")

                batch = identify_names([{"name": "fr_JM_3560"}], entries=True)
                self.assertTrue(batch[0]["isCertified"])
                self.assertEqual(len(batch[0]["issueEntries"]), 1)

                w_res = handle_command({"cmd": "search_publications", "query": "Mickey", "limit": 5})
                self.assertTrue(any(p["code"] == "fr/JM" for p in w_res))


if __name__ == "__main__":
    unittest.main()
