"""scripts/count_delayed.py: the delayed-offer rule by hand."""
import os, sys
from types import SimpleNamespace as NS
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from count_delayed import delayed_offer_deal


def test_delayed_offer_deal_by_hand():
    prov = NS(pending_accept=3, pending_bid=7)               # provider accepted the operator offer sent in round 3
    assert delayed_offer_deal(dict(agreement=1, bid=7), prov, {3: 1}) == 1     # it arrived one round late
    assert delayed_offer_deal(dict(agreement=1, bid=7), prov, {3: 0}) == 0     # on time
    assert delayed_offer_deal(dict(agreement=1, bid=5), prov, {3: 1}) == 0     # contract is another bid
    assert delayed_offer_deal(dict(agreement=0, bid=None), prov, {3: 1}) == 0  # no agreement
    assert delayed_offer_deal(dict(agreement=1, bid=7), NS(pending_accept=None, pending_bid=None), {}) == 0
