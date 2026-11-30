"""Does a shader function declare a variable with the name of one of its own parameters?

Kernel and device-function arguments keep their source names in the shader text, and the
lowering names its temporaries itself (``r_6``, ``k_3``, ``mask_4``, fixed names in the
templates). A declaration in a nested block that takes a parameter's name is legal C++ and
changes what every later use of the name reads: ``for (int k_3 = ...)`` replaced the argument
``k_3`` by the loop counter, and ``int r_6 = r_5 * r_6;`` read the new variable in its own
initialiser. The generators that number their names step aside for an argument (see
``GenericLowerer._next_var``); this module is the check on the finished text, so that a name
produced any other way is refused instead of compiled.

The reading is of tokens, not of C++. A declaration of ``name`` is taken to be

* ``name`` directly after another identifier that is not a statement keyword
  (``int name``, ``Pair name``, ``auto name``), or
* ``name`` after ``*`` or ``&`` that follow a type at the start of a statement or of a
  ``for`` header (``volatile device float* name``), or
* ``name`` after a comma of a statement that opens with a type and a name
  (``int first = 0, name = 1``).

A product ``a * name`` or a cast ``(int)name`` is neither. A reading that errs calls a use a
declaration, and the kernel is refused by name; it does not let a declaration through as a use
for the forms the emitter writes.
"""

import re

_TOKEN = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|#(?:\\\n|[^\n])*"
    r"|[A-Za-z_]\w*|\d[\w.]*|\[\[|\]\]|::|->|.",
    re.S,
)
_IDENT = re.compile(r"[A-Za-z_]\w*\Z")
# An identifier that can stand directly before a name without declaring it.
_NOT_A_TYPE = frozenset({"return", "else", "case", "goto", "sizeof", "do", "new", "delete", "throw", "typename"})
_NOT_A_FUNCTION = frozenset({"struct", "union", "enum", "class", "namespace", "typedef", "using"})


def _tokens(text):
    found = []
    for match in _TOKEN.finditer(text):
        token = match.group()
        if token.isspace() or token[0] in "\"'#" or token.startswith(("//", "/*")):
            continue
        found.append(token)
    return found


def _is_ident(token):
    return bool(_IDENT.match(token))


def _parameters(tokens):
    """Names declared by a parameter list (the tokens between its parentheses)."""
    names, current, depth, attribute = [], [], 0, False
    for token in [*tokens, ","]:
        if token == "[[":
            attribute = True
        elif token == "]]":
            attribute = False
        elif attribute:
            continue
        elif token in "([{":
            depth += 1
        elif token in ")]}":
            depth -= 1
        elif token == "," and depth == 0:
            idents = [t for t in current if _is_ident(t)]
            if len(idents) >= 2:
                names.append(idents[-1])
            current = []
        elif depth == 0:
            current.append(token)
    return names


def _declared(body, names):
    """Parameter names the body declares again, in order of appearance."""
    found = []
    for index, token in enumerate(body):
        if token not in names or token in found or index == 0:
            continue
        before = body[index - 1]
        if before in (".", "->", "::"):
            continue
        if _is_ident(before):
            if before not in _NOT_A_TYPE:
                found.append(token)
            continue
        if before == ",":
            if _later_declarator(body, index):
                found.append(token)
            continue
        if before not in ("*", "&"):
            continue
        # ``type * name``: a declaration when the type opens a statement, a for header or a
        # declarator list; a product otherwise.
        start = index - 1
        while start > 0 and body[start] in ("*", "&"):
            start -= 1
        if not _is_ident(body[start]) or body[start] in _NOT_A_TYPE:
            continue
        while start > 0 and _is_ident(body[start - 1]) and body[start - 1] not in _NOT_A_TYPE:
            start -= 1
        opener = body[start - 1] if start > 0 else "{"
        if opener in (";", "{", "}") or (opener == "(" and start > 1 and body[start - 2] == "for"):
            found.append(token)
    return found


def _later_declarator(body, index):
    """Is ``body[index]`` a later name of ``type first = ..., name``? Not an argument of a call."""
    depth, start = 0, index - 1
    while start > 0:
        token = body[start]
        if token in (")", "]"):
            depth += 1
        elif token in ("(", "["):
            if depth == 0:
                return False
            depth -= 1
        elif token in (";", "{", "}") and depth == 0:
            break
        start -= 1
    head = body[start + 1 : start + 3]
    return len(head) == 2 and all(_is_ident(token) for token in head) and head[0] not in _NOT_A_TYPE


def redeclared_parameters(text):
    """``[(function name, parameter name), ...]`` for every parameter its function declares again."""
    tokens = _tokens(text)
    found = []
    index, statement = 0, 0  # statement: where the current top-level statement began
    while index < len(tokens):
        token = tokens[index]
        if token in (";", "}"):
            statement = index + 1
        elif token == "{":
            close = _matching(tokens, index, "{", "}")
            head = tokens[statement:index]
            if "(" in head and not (head and head[0] in _NOT_A_FUNCTION):
                first = head.index("(")
                last = _matching(head, first, "(", ")")
                parameters = _parameters(head[first + 1 : last])
                names = set(parameters)
                name = head[first - 1] if first and _is_ident(head[first - 1]) else "?"
                # A source parameter may have the same spelling as a Metal builtin
                # parameter in this signature. Reject it before compiling the text.
                seen = set()
                for parameter in parameters:
                    if parameter in seen:
                        found.append((name, parameter))
                    seen.add(parameter)
                found.extend((name, parameter) for parameter in _declared(tokens[index : close + 1], names))
            index = close
            statement = index + 1
        index += 1
    return found


def _matching(tokens, start, opening, closing):
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == opening:
            depth += 1
        elif tokens[index] == closing:
            depth -= 1
            if depth == 0:
                return index
    return len(tokens) - 1


def refuse_redeclared_parameters(text):
    found = redeclared_parameters(text)
    if found:
        from triton_msl.errors import MetalNonRecoverableError

        function, name = found[0]
        raise MetalNonRecoverableError(
            f"the shader function {function!r} redeclares its argument {name!r}, "
            f"which would replace the argument {name!r} wherever the name is read after it. Refusing "
            "(correct-or-refuse). Rename the argument.",
            op_name="builtin.module",
        )
