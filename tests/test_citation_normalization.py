from scholarly.sources.openalex import parse_work


def test_invalid_items_do_not_discard_valid_citations():
    work = parse_work(
        {
            "id": "W123",
            "title": "Example",
            "referenced_works": [None, "https://openalex.org/W456", 789, "w999", "w456", "https://openalex.org/W123"],
        }
    )

    assert work.referenced_works == ["W456", "W999"]
