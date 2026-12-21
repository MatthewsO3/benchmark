After your yes/no answer, give the evidence that proves it: the smallest set of source line
ranges a reviewer would need to read to check your answer without reading anything else.

    EVIDENCE: ["path/to/file.c:120-134", "include/linux/foo.h:42-42"]

- Paths are relative to the repository root; line numbers are 1-based and inclusive, as
  your read tool shows them.
- Give one range per fact the proof needs. If the answer depends on a macro, constant,
  inline helper or struct field, cite both the place it is used and its definition. If it
  depends on what a called function does, cite the call and the relevant lines of the
  callee.
- Cite only lines you have actually read. Keep ranges tight: lines that are not needed for
  the proof count against you.
