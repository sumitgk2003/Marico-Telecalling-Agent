"""§7.4 product matching: native script, misspellings, spoken sizes; never guess between pack sizes."""
import pytest

from agent.data import build_db, connect
from agent.matching import match_products
from agent.tools import CallSession, SalesTools


@pytest.fixture(scope="module")
def products():
    return [dict(r) for r in connect().execute("SELECT * FROM products")]


@pytest.mark.parametrize("said, skus", [
    # the cases listed in CLAUDE.md §7.4
    ("पैराशूट 500 ml", ["P001"]),
    ("saffola gol 1 litre", ["P006"]),
    ("parachute small bottle", ["P002", "P004", "P005"]),       # smallest bottles, still 3 variants: ask
    ("livan serum chhota", ["P013"]),
    ("set vet gel", ["P014"]),
    ("asdf qwerty", []),
    # scripts, inflections, spoken sizes
    ("सफोला गोल्ड एक लीटर", ["P006"]),
    ("పారాచూట్ 500 ml", ["P001"]),
    ("பாராசூட் 500 ml", ["P001"]),
    ("సఫోలా గోల్డ్ 1 లీటర్", ["P006"]),
    ("ಲಿವಾನ್ ಸೀರಮ್ 50 ml", ["P013"]),
    ("सेट वेट जेल", ["P014"]),
    ("पैराशुट नारियल तेल दो सौ एमएल", ["P002"]),
    ("aadha litre parachute", ["P001"]),
    ("पांच लीटर सफोला", ["P007"]),
    ("Parachute 500 wala", ["P001"]),
    ("Nihar 200", ["P017"]),
    ("Saffola Masala Oats", ["P011"]),                          # not plain Saffola Oats too
    ("Set Wet deo", ["P015"]),
    ("shahad", ["P019"]),
    ("parachute hair cream", ["P016"]),
    ("Parachute Aloe Vera 200 ml", ["P005"]),
])
def test_match(products, said, skus):
    assert match_products(said, products).skus == skus


@pytest.mark.parametrize("said, skus", [
    ("Saffola Gold", ["P006", "P007"]),                         # size not said: never pick a pack
    ("सफोला गोल्ड", ["P006", "P007"]),
    ("nariyal tel", ["P001", "P002", "P003", "P017", "P018"]),  # generic: brand + size needed
    ("coconut oil 200 ml", ["P002", "P017"]),
    ("Saffola tel", ["P006", "P007", "P008"]),                  # edible oils, not oats/honey
    ("पॅराशूट खोबरेल तेलाचे", ["P001", "P002", "P003"]),         # Marathi inflection
])
def test_ambiguous_stays_ambiguous(products, said, skus):
    assert sorted(match_products(said, products).skus) == skus


def test_ordinary_words_do_not_become_products(products):
    assert match_products("पटेल स्टोअर मधून", products).skus == []      # मध (honey) inside मधून
    assert match_products("haan ji bhej do", products).skus == []


def test_size_not_available_is_explained(products):
    m = match_products("Saffola Gold 2 litre", products)
    assert sorted(m.skus) == ["P006", "P007"] and "1 litre" in m.note and "5 litre" in m.note


def test_set_item_by_native_name(tmp_path):
    build_db(db=tmp_path / "t.db")
    con = connect(tmp_path / "t.db")
    t = SalesTools(con, CallSession())
    t.start_call("R002")
    t.heard("haan ji main hi hoon")
    t.verify_identity(True)
    t.heard("पैराशूट 500 ml के 6 पीस")
    assert t.set_item_quantity("पैराशूट 500 ml", 6)["ok"] and t.s.cart == {"P001": 6}
    t.heard("Saffola Gold 2 litre ke 3")
    r = t.set_item_quantity("Saffola Gold 2 litre", 3)
    assert r["error"] == "ambiguous_product" and "No 2 litre pack" in r["agent_instruction"]
