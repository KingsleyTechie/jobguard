from jobguard.lexicon import ALL_SCAM_PHRASES, SCAM_KEYWORD_LEXICON, red_flags, scam_keyword_hits


def test_lexicon_size_matches_paper():
    assert len(SCAM_KEYWORD_LEXICON) == 7
    assert len(ALL_SCAM_PHRASES) == 47
    assert len(set(ALL_SCAM_PHRASES)) == 47


def test_phrases_are_lowercase():
    assert all(p == p.lower() for p in ALL_SCAM_PHRASES)


def test_red_flags_groups_hits_by_category():
    flags = red_flags("URGENT HIRING! Pay the Processing Fee and contact us on WhatsApp.")
    assert flags["upfront_payment"] == ["processing fee"]
    assert flags["urgency_pressure"] == ["urgent hiring"]
    assert flags["unsolicited_or_wrong_channel"] == ["contact us on whatsapp"]


def test_clean_posting_has_no_flags():
    text = "Senior accountant, CPA preferred, hybrid work, apply on our careers page."
    assert red_flags(text) == {}
    assert scam_keyword_hits(text) == 0


def test_hit_count():
    assert scam_keyword_hits("processing fee and a starter kit, act now") == 3
