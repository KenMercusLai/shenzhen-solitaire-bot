from shenzhen import cards
from shenzhen.cards import num, dragon, FLOWER, stacks_on, card_label, parse_label, Suit


def test_encoding_partitions():
    seen = set()
    for suit in range(3):
        for rank in range(1, 10):
            c = num(suit, rank)
            assert 1 <= c <= 27
            assert cards.is_number(c) and not cards.is_dragon(c) and not cards.is_flower(c)
            assert cards.suit_of(c) == suit and cards.rank_of(c) == rank
            seen.add(c)
    assert len(seen) == 27
    for suit in range(3):
        d = dragon(suit)
        assert 28 <= d <= 30 and cards.is_dragon(d) and cards.suit_of(d) == suit
    assert cards.is_flower(FLOWER)


def test_label_roundtrip():
    for c in [num(Suit.RED, 5), num(Suit.GREEN, 1), num(Suit.BLACK, 9), dragon(Suit.RED), dragon(Suit.BLACK), FLOWER]:
        assert parse_label(card_label(c)) == c
    assert card_label(num(Suit.GREEN, 3)) == "G3"
    assert card_label(dragon(Suit.BLACK)) == "BD"
    assert card_label(FLOWER) == "FL"


def test_stacks_on():
    assert stacks_on(num(Suit.RED, 5), num(Suit.GREEN, 6))      # one lower, diff suit
    assert stacks_on(num(Suit.RED, 5), num(Suit.BLACK, 6))
    assert not stacks_on(num(Suit.RED, 5), num(Suit.RED, 6))    # same suit
    assert not stacks_on(num(Suit.RED, 5), num(Suit.GREEN, 4))  # wrong rank
    assert not stacks_on(dragon(Suit.RED), num(Suit.GREEN, 6))  # dragon never stacks
    assert not stacks_on(FLOWER, num(Suit.GREEN, 6))
