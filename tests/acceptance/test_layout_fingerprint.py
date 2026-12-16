"""Acceptance: the structural fingerprint tracks layout, not just a bag of markers.

Defect pinned: the fingerprint hashed at most ~10 marker flags, so unrelated
formats (a settlement line and a refund email) shared one bucket; a new format could
inherit an old format's steady-state 1% audit rate on day one.
"""
import json

from core import sampler
from core.sampler import Sampler, structural_fingerprint as fp

SETTLEMENT = "SETTLEMENT #TX-8041 | Qty=32 @ USD 98.00 | Fee/Tax: 11% | Discount: 3%"
REFUND = "Refund #R-1: customer@x.com returned 2 items, 4.50 each; 10% fee, 1% promo"


def test_unrelated_layouts_get_different_buckets():
    assert fp(SETTLEMENT) != fp(REFUND)


def test_html_and_plain_text_with_same_markers_differ():
    html = '<div class="o" data-id="AO-1"><span class="qty">32</span> @ $98.00 - tax: 11%</div>'
    plain = "Order AO-1: qty 32 @ $98.00 - tax: 11%"
    assert fp(html) != fp(plain)


def test_same_template_with_different_values_still_collides():
    a = "SETTLEMENT #TX-8041 | Qty=32 @ USD 98.00 | Fee/Tax: 11% | Discount: 3%"
    b = "SETTLEMENT #TX-9 | Qty=1200 @ USD 1.50 | Fee/Tax: 7% | Discount: 15%"
    assert fp(a) == fp(b)
    assert fp("GET /api/users 200 34ms") == fp("POST /x/y 503 812ms")
    assert fp("Invoice 40 units at $120 each") == fp("Invoice 4 units at $9 each")


def test_trailing_sentence_noise_does_not_split_a_template():
    a = "Order #302: 85 titanium containers @ $450.00 per unit. Tax: 10%. Status: NOT URGENT. No discount."
    b = "Order #303: 120 steel rods @ $15.50 per unit. Tax: 8%. Status: NOT URGENT."
    assert fp(a) == fp(b)


def test_html_tag_names_matter():
    a = '<tr><td>32</td><td>98.00</td></tr>'
    b = '<li><b>32</b><i>98.00</i></li>'
    assert fp(a) != fp(b)


def test_negation_still_separates():
    assert fp("Status: URGENT. Tax: 10%.") != fp("Status: NOT URGENT. Tax: 10%.")


def test_fingerprint_shape_and_determinism():
    f = fp(SETTLEMENT)
    assert f == fp(SETTLEMENT)
    assert len(f) == 8 and all(c in "0123456789abcdef" for c in f)


def test_fingerprint_version_is_persisted_and_enforced(tmp_path):
    assert sampler.FINGERPRINT_VERSION == 2
    path = tmp_path / "s.json"
    s = Sampler()
    s.observe_clean("abcd1234")
    s.save(str(path), version=3)
    payload = json.loads(path.read_text())
    assert payload["fingerprint_version"] == 2
    assert Sampler().load(str(path), version=3) is True

    payload.pop("fingerprint_version")                 # state written by an older fingerprint version
    path.write_text(json.dumps(payload))
    fresh = Sampler()
    assert fresh.load(str(path), version=3) is False   # evidence from old buckets is discarded
    assert fresh.status() == {}
