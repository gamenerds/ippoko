import pytest

from ippoko.pointer.protocol import Act, Blocked, Ready, Result, decode, encode
from ippoko.pointer.types import Outcome


@pytest.mark.parametrize(
    "message",
    [
        Act("a1", 'Click the "Send" button', 9.0),
        Ready(),
        Blocked(("accessibility",)),
        Result("a1", Outcome.RELEASED),
        Result("a2", Outcome.FAILED, "the screen is locked"),
    ],
)
def test_a_message_survives_the_wire(message):
    assert decode(encode(message)) == message


@pytest.mark.parametrize("line", ["", "not json", "[]", '{"type":"nope"}', '{"type":"act"}', '{"type":"result","id":"a","outcome":"exploded"}'])
def test_a_line_that_is_not_ours_is_refused(line):
    with pytest.raises(ValueError):
        decode(line)
