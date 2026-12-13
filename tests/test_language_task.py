import itertools
import unittest

from semantimill.language_task import (
    Colour,
    Container,
    Destination,
    InstructionRefused,
    RefusalReason,
    Referent,
    TaskSpec,
    parse_task_instruction,
)
from semantimill.shape_sorting import Shape, ShapeColor


class ValidGrammarTests(unittest.TestCase):
    def test_every_colour_shape_container_combination(self):
        combinations = list(itertools.product(Colour, Shape, Container))
        self.assertEqual(len(combinations), 18)
        for colour, shape, container in combinations:
            instruction = f"Put the {colour.value} {shape.value} into the {container.value}"
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    parse_task_instruction(instruction),
                    TaskSpec(
                        referent=Referent(colour=colour, shape=shape),
                        destination=Destination(category=container),
                    ),
                )

    def test_every_shape_container_combination_without_colour(self):
        combinations = list(itertools.product(Shape, Container))
        self.assertEqual(len(combinations), 6)
        for shape, container in combinations:
            instruction = f"Put the {shape.value} into the {container.value}"
            with self.subTest(instruction=instruction):
                spec = parse_task_instruction(instruction)
                self.assertIsNone(spec.referent.colour)
                self.assertIs(spec.referent.shape, shape)
                self.assertIsNone(spec.referent.category)
                self.assertIs(spec.destination.category, container)
                self.assertIsNone(spec.destination.colour)

    def test_case_whitespace_and_final_full_stop(self):
        expected = TaskSpec(
            Referent(colour=Colour.BLUE, shape=Shape.SQUARE),
            Destination(Container.CUP),
        )
        for instruction in (
            "Put the blue square into the cup.",
            "PUT THE BLUE SQUARE INTO THE CUP",
            "  put   the\tBlue\nsquare  into the   cup  ",
            "Put the blue square into the cup .",
        ):
            with self.subTest(instruction=instruction):
                self.assertEqual(parse_task_instruction(instruction), expected)

    def test_colours_share_values_with_shape_color(self):
        for color in ShapeColor:
            self.assertEqual(Colour(color.value).value, color.value)


class RefusalTests(unittest.TestCase):
    def assert_refused(self, instruction, reason, token):
        with self.assertRaises(InstructionRefused) as caught:
            parse_task_instruction(instruction)
        self.assertIs(caught.exception.reason, reason)
        self.assertEqual(caught.exception.token, token)
        if token is not None:
            self.assertIn(repr(token), str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)

    def test_unknown_colours(self):
        for colour in ("red", "green", "purple", "turquoise"):
            with self.subTest(colour=colour):
                self.assert_refused(
                    f"Put the {colour} square into the cup", RefusalReason.UNKNOWN_COLOUR, colour
                )

    def test_unknown_shapes(self):
        self.assert_refused("Put the blue cube into the cup", RefusalReason.UNKNOWN_SHAPE, "cube")
        self.assert_refused("Put the star into the cup", RefusalReason.UNKNOWN_SHAPE, "star")

    def test_unknown_containers(self):
        for container in ("box", "bowl", "bin", "mug"):
            with self.subTest(container=container):
                self.assert_refused(
                    f"Put the blue square into the {container}",
                    RefusalReason.UNKNOWN_CONTAINER,
                    container,
                )

    def test_missing_article(self):
        self.assert_refused("Put blue square into the cup", RefusalReason.MISSING_ARTICLE, "blue")
        self.assert_refused("Put the blue square into cup", RefusalReason.MISSING_ARTICLE, "cup")
        self.assert_refused("Put a blue square into the cup", RefusalReason.MISSING_ARTICLE, "a")

    def test_extra_clauses(self):
        self.assert_refused(
            "Put the blue square into the cup and then put the circle into the pocket",
            RefusalReason.EXTRA_CLAUSE,
            "and",
        )
        self.assert_refused(
            "Put the blue square into the cup, then wave", RefusalReason.EXTRA_CLAUSE, ","
        )
        self.assert_refused(
            "Put the blue square into the cup then stop", RefusalReason.EXTRA_CLAUSE, "then"
        )
        self.assert_refused(
            "Put the blue square into the cup quickly", RefusalReason.UNEXPECTED_TOKEN, "quickly"
        )

    def test_negations(self):
        self.assert_refused("Do not put the blue square into the cup", RefusalReason.NEGATION, "not")
        self.assert_refused("Don't put the blue square into the cup", RefusalReason.NEGATION, "don't")
        self.assert_refused("Don\u2019t put the blue square into the cup", RefusalReason.NEGATION, "don't")
        self.assert_refused("Put the blue square not into the cup", RefusalReason.NEGATION, "not")
        self.assert_refused("Never put the blue square into the cup", RefusalReason.NEGATION, "never")

    def test_empty_input(self):
        for instruction in ("", "   ", "\n\t", "."):
            with self.subTest(instruction=instruction):
                self.assert_refused(instruction, RefusalReason.EMPTY, None)

    def test_non_string_input(self):
        for value, type_name in ((None, "NoneType"), (42, "int"), (b"Put the blue square into the cup", "bytes"), (["Put"], "list")):
            with self.subTest(value=value):
                self.assert_refused(value, RefusalReason.NOT_A_STRING, type_name)

    def test_other_verbs_and_prepositions(self):
        self.assert_refused("Move the blue square into the cup", RefusalReason.UNKNOWN_VERB, "move")
        self.assert_refused("Put the blue square in the cup", RefusalReason.MISSING_PREPOSITION, "in")
        self.assert_refused("Please put the blue square into the cup", RefusalReason.UNKNOWN_VERB, "please")

    def test_incomplete_and_punctuation(self):
        self.assert_refused("Put the blue square", RefusalReason.INCOMPLETE, None)
        self.assert_refused("Put the blue square into the", RefusalReason.INCOMPLETE, None)
        self.assert_refused("Put the blue square into the cup!", RefusalReason.UNSUPPORTED_CHARACTER, "!")
        self.assert_refused("Put the blue square into the cup..", RefusalReason.UNSUPPORTED_CHARACTER, ".")

    def test_v1_pocket_grammar_is_not_accepted(self):
        self.assert_refused(
            "Put the teal triangle into the triangle pocket",
            RefusalReason.UNKNOWN_CONTAINER,
            "triangle",
        )


class SpecValidationTests(unittest.TestCase):
    def test_referent_needs_shape_or_category(self):
        with self.assertRaises(ValueError):
            Referent(colour=Colour.BLUE)
        self.assertEqual(Referent(category="block").category, "block")

    def test_destination_requires_container(self):
        with self.assertRaises(ValueError):
            Destination("cup")


if __name__ == "__main__":
    unittest.main()
