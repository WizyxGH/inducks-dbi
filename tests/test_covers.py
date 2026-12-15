"""inducks_dbi.covers on invented data: synthetic images, an in-memory ISV subset."""
import io
import random
import sqlite3
import unittest

from PIL import Image, ImageDraw

from inducks_dbi.vision import covers as C


def picture(seed: int, logo: str = "", shift: int = 0) -> bytes:
    """A random 'drawing' under a title band; the same seed is the same drawing."""
    rnd = random.Random(seed)
    im = Image.new("RGB", (300, 450), "white")
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = rnd.randrange(0, 300), rnd.randrange(130, 450)
        d.ellipse((x + shift, y, x + shift + rnd.randrange(20, 90), y + rnd.randrange(20, 90)),
                  fill=tuple(rnd.randrange(256) for _ in range(3)))
    d.rectangle((0, 0, 300, 110), fill="red" if logo else "blue")
    d.text((20, 40), logo or "LOGO", fill="white")
    out = io.BytesIO()
    im.save(out, "JPEG", quality=80)
    return out.getvalue()


def database():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE inducks_storyversion (storyversioncode TEXT, storycode TEXT, entirepages TEXT);
        CREATE TABLE inducks_entry (entrycode TEXT, issuecode TEXT, storyversioncode TEXT, position TEXT);
        CREATE TABLE inducks_entryurl (entrycode TEXT, sitecode TEXT, pagenumber TEXT, url TEXT, storycode TEXT);
        INSERT INTO inducks_storyversion VALUES ('S 1','S 1','10'), ('S 2','S 2','12'), ('S 3','S 3','14'), ('S 9','S 9','24'), ('CV A','CV A','1'), ('CV B','CV B','1');
        INSERT INTO inducks_entry VALUES
          ('dk/X 1a','dk/X 1','CV A','a'), ('dk/X 1b','dk/X 1','S 1','b'), ('dk/X 1c','dk/X 1','S 2','c'), ('dk/X 1d','dk/X 1','S 9','d'),
          ('no/Y 9a','no/Y 9','CV B','a'), ('no/Y 9b','no/Y 9','S 2','b'), ('no/Y 9c','no/Y 9','S 3','c'),
          ('se/Z 5a','se/Z 5','CV A','a'), ('se/Z 5b','se/Z 5','S 3','b');
        INSERT INTO inducks_entryurl VALUES
          ('dk/X 1a','webusers','1','x1a.jpg','CV A'), ('dk/X 1d','webusers','1','x1d.jpg','S 9'), ('dk/X 1d','webusers','2','x1d2.jpg','S 9'), ('se/Z 5a','webusers','1','z5a.jpg','CV A'),
          ('no/Y 9a','webusers','1','y9a.jpg','CV B'), ('no/Y 9a','thumbnails','1','y9a.jpg','CV B');
    """)
    return lambda sql, params=(): conn.execute(sql, params).fetchall()


IMAGES = {C.scan_url("x1a.jpg"): picture(1, "DANSK"), C.scan_url("z5a.jpg"): picture(1, "SVENSK", 6),
          C.scan_url("y9a.jpg"): picture(2, "NORSK")}


class Covers(unittest.TestCase):
    def test_same_drawing_under_another_logo_is_close(self):
        self.assertLess(C.distance(C.dhash(picture(1)), C.dhash(picture(1, "DANSK", 6))), C.MAX_DISTANCE)
        self.assertGreater(C.distance(C.dhash(picture(1)), C.dhash(picture(2))), C.MAX_DISTANCE)

    def test_candidates_are_covers_of_issues_sharing_the_stories(self):
        found = C.cover_candidates(database(), ["S 1", "S 2", "S 3"])
        self.assertEqual(found, {"CV A": [C.scan_url("x1a.jpg"), C.scan_url("z5a.jpg")],
                                 "CV B": [C.scan_url("y9a.jpg")]})

    def test_reprinted_cover_found(self):
        code = C.find_cover_code(database(), picture(1, "LTB"), ["S 1", "S 2", "S 3"], IMAGES.get, log=lambda *_: None)
        self.assertEqual(code, "CV A")

    def test_new_cover_gets_no_code(self):
        code = C.find_cover_code(database(), picture(7, "LTB"), ["S 1", "S 2", "S 3"], IMAGES.get, log=lambda *_: None)
        self.assertIsNone(code)

    def test_story_found_from_its_first_page(self):
        query = database()
        self.assertEqual(C.page_candidates(query, ["S 1", "S 2"]), {"S 9": [C.scan_url("x1d.jpg")]})
        pages = {C.scan_url("x1d.jpg"): picture(3, "DANSK")}
        self.assertEqual(C.find_story_code(query, picture(3, "TEIL 1"), ["S 1", "S 2"], pages.get, log=lambda *_: None), "S 9")
        self.assertIsNone(C.find_story_code(query, picture(8), ["S 1", "S 2"], pages.get, log=lambda *_: None))

    def test_story_found_from_first_page_by_length_when_no_known_stories(self):
        query = database()
        pages = {C.scan_url("x1d.jpg"): picture(3, "GR")}
        self.assertEqual(
            C.find_story_code(query, picture(3, "PR"), [], pages.get, pages=24, log=lambda *_: None),
            "S 9",
        )
        self.assertIsNone(
            C.find_story_code(query, picture(3, "PR"), [], pages.get, pages=99, log=lambda *_: None)
        )

    def test_unreadable_image_or_no_stories(self):
        self.assertIsNone(C.find_cover_code(database(), b"not an image", ["S 1", "S 2"], IMAGES.get, log=lambda *_: None))
        self.assertIsNone(C.find_cover_code(database(), picture(1), [], IMAGES.get, log=lambda *_: None))

    def test_cover_characters_filter_disambiguates_candidates(self):
        conn = sqlite3.connect(":memory:")
        conn.executescript("""
            CREATE TABLE inducks_storyversion (storyversioncode TEXT, storycode TEXT, entirepages TEXT);
            CREATE TABLE inducks_entry (entrycode TEXT, issuecode TEXT, storyversioncode TEXT, position TEXT);
            CREATE TABLE inducks_entryurl (entrycode TEXT, sitecode TEXT, pagenumber TEXT, url TEXT, storycode TEXT);
            CREATE TABLE inducks_appearance (storyversioncode TEXT, charactercode TEXT);
            INSERT INTO inducks_storyversion VALUES ('S 1','S 1','10'), ('CV A','CV A','1'), ('CV B','CV B','1');
            INSERT INTO inducks_entry VALUES
              ('dk/X 1a','dk/X 1','CV A','a'), ('dk/X 1b','dk/X 1','S 1','b'),
              ('no/Y 9a','no/Y 9','CV B','a'), ('no/Y 9b','no/Y 9','S 1','b');
            INSERT INTO inducks_entryurl VALUES
              ('dk/X 1a','webusers','1','x1a.jpg','CV A'),
              ('no/Y 9a','webusers','1','y9a.jpg','CV B');
            INSERT INTO inducks_appearance VALUES ('CV A', 'DD'), ('CV B', 'MM');
        """)
        q = lambda sql, params=(): conn.execute(sql, params).fetchall()
        filtered = C._filter_candidates_by_characters(q, {"CV A": ["u1"], "CV B": ["u2"]}, ["DD"])
        self.assertEqual(filtered, {"CV A": ["u1"]})

    def test_find_cover_reprint_entry_when_storycode_missing(self):
        conn = sqlite3.connect(":memory:")
        conn.executescript("""
            CREATE TABLE inducks_storyversion (storyversioncode TEXT, storycode TEXT);
            CREATE TABLE inducks_entry (entrycode TEXT, issuecode TEXT, storyversioncode TEXT, position TEXT);
            CREATE TABLE inducks_entryurl (entrycode TEXT, sitecode TEXT, pagenumber TEXT, url TEXT, storycode TEXT);
            INSERT INTO inducks_storyversion VALUES ('S 1','S 1'), ('S 2','S 2');
            INSERT INTO inducks_entry VALUES
              ('dk/X 1a','dk/X 1','','a'), ('dk/X 1b','dk/X 1','S 1','b'), ('dk/X 1c','dk/X 1','S 2','c');
            INSERT INTO inducks_entryurl VALUES
              ('dk/X 1a','webusers','1','x1a.jpg','');
        """)
        q = lambda sql, params=(): conn.execute(sql, params).fetchall()
        ec = C.find_cover_reprint_entry(q, picture(1, "LTB"), ["S 1", "S 2"], IMAGES.get, log=lambda *_: None)
        self.assertEqual(ec, "dk/X 1a")

    def test_global_dhash_index_finds_cover_without_stories(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "cover_dhash_index.json.gz"
            count = C.build_cover_dhash_index(database(), IMAGES.get, idx_path, log=lambda *_: None)
            self.assertGreaterEqual(count, 2)
            code, _ = C.find_cover_by_dhash_index(picture(1, "RS"), index_path=idx_path)
            self.assertEqual(code, "CV A")


if __name__ == "__main__":
    unittest.main()
