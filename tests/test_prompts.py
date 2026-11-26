from videoanalyser.prompts import clean_words, parse_multi_frame


def test_clean_words():
    assert clean_words("Person walking, quickly to the door.") == "Person walking quickly"


def test_parse_numbered():
    assert parse_multi_frame("1: person standing\n2. person walks\nFrame 3) person sits", 3) == [
        "person standing", "person walks", "person sits"]


def test_parse_loose_and_missing():
    assert parse_multi_frame("person standing\nperson walking", 3) == ["person standing", "person walking", ""]
    assert parse_multi_frame("2: b\n1: a", 2) == ["a", "b"]
