"""Read the output of a job's shell command without waiting for what it left behind."""

import codecs
import io

# How long to wait for the rest of the output once the command's time is up.
LAST_OUTPUT_SECONDS = 1.0


def read_output(stream):
    """Yield the text of a ``Popen(text=True)`` pipe as it arrives, then close the pipe.

    For use in a daemon thread. A process that the command started may hold the pipe
    for as long as it runs, and closing it from another thread would wait for the read.
    So the reading thread closes it, and the caller only joins that thread with a limit.
    """
    decoder = io.IncrementalNewlineDecoder(
        codecs.getincrementaldecoder(stream.encoding)("replace"), translate=True)
    with stream:
        while data := stream.buffer.read1(4096):
            yield decoder.decode(data)
        yield decoder.decode(b"", final=True)
