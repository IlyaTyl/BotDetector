from string import Formatter

from src.dataset_templates import TEMPLATE_FAMILIES, TIME_MARKERS, TOPICS


def test_topic_structure():
    assert len(TOPICS) == 5
    assert all(len(subjects) == 10 and len(set(subjects)) == 10 for subjects in TOPICS.values())
    assert len(TIME_MARKERS) == len(set(TIME_MARKERS)) == 5


def test_template_structure():
    assert len(TEMPLATE_FAMILIES) == 20
    templates = []
    for family in TEMPLATE_FAMILIES:
        assert len(family) == 2
        for variants in family:
            assert len(variants) == 2
            for template in variants:
                fields = {name.lower() for _, name, _, _ in Formatter().parse(template) if name}
                assert fields == {"subject", "when"}
                templates.append(template)
    assert len(templates) == len(set(templates)) == 80
