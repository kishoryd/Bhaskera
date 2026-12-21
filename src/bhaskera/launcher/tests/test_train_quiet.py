"""The job log drops Ray's repeated, harmless State API warning and keeps every other line."""
import io

from bhaskera.launcher.train import HARMLESS_RAY_LINES, QuietStream

NOISE = "(PlacementGroupCleaner pid=1) Failed to query Ray Train Controller actor state. State API may be temporarily unavailable.\n"


def test_the_warning_is_dropped_and_other_lines_stay():
    out = io.StringIO()
    quiet = QuietStream(out)
    quiet.write("step 1 loss 2.0\n" + NOISE + "step 2 loss 1.9\n")
    quiet.flush()
    assert out.getvalue() == "step 1 loss 2.0\nstep 2 loss 1.9\n"


def test_a_line_written_in_pieces_is_judged_whole():
    out = io.StringIO()
    quiet = QuietStream(out)
    for piece in (NOISE[:30], NOISE[30:-1], "\n", "kept", "\n"):   # print() writes the text and the newline separately
        quiet.write(piece)
    assert out.getvalue() == "kept\n"


def test_the_phrase_list_is_what_the_filter_uses():
    out = io.StringIO()
    QuietStream(out, phrases=("secret",)).write("a secret line\nplain\n")
    assert out.getvalue() == "plain\n"
    assert HARMLESS_RAY_LINES
