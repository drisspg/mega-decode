"""A regular package, so that a tools package elsewhere on the path cannot shadow this one.

It holds only this docstring: Python runs it before verify's launcher can start a Python that
reads no bytecode, and runs it from bytecode that a same-size edit leaves looking current, so a
statement here could run as an earlier version wrote it. tests/test_verify.py keeps it so.
"""
