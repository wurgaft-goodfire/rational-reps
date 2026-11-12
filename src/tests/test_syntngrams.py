from src.code.syntngrams import STANFORD_TO_UD, parse_arc


def test_parse_arc_reads_head_word_and_relation_and_the_dependent():
    """'cat' as a subject (its own relation nsubj) with a det child 'the': one count of
    (cat, nsubj) x (det, the); relations are mapped to UD and unmapped ones dropped."""
    line = "cat\tthe/DT/det/2 cat/NN/nsubj/0\t57\t1990,30\t2000,27"
    assert parse_arc(line) == (("cat", "nsubj"), ("det", "the"), 57)
    assert parse_arc("x\tx/NN/dobj/0 big/JJ/amod/1\t3\t2000,3") == (("x", "obj"), ("amod", "big"), 3)
    assert parse_arc("in\tin/IN/prep/0 town/NN/pobj/1\t9\t2000,9") is None          # prepositions do not map
    assert STANFORD_TO_UD["nn"] == "compound" and STANFORD_TO_UD["ROOT"] == "root"
