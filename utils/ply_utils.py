import os
from pathlib import Path
from uuid import uuid4
import numpy as np


PLY_TYPES = {"char": "|i1", "uchar": "|u1", "short": "<i2", "ushort": "<u2",
             "int": "<i4", "uint": "<u4", "float": "<f4", "double": "<f8"}
VERTEX_ELEMENT = "vertex"


def write_ply(path, elements, *, create_only=False):
    names = {dtype: name for name, dtype in PLY_TYPES.items()}
    lines = ['ply', 'format binary_little_endian 1.0']
    packed = []
    for name, data in elements:
        fields = data.dtype.names
        types = [data.dtype.fields[field][0].str for field in fields]
        lines.append(f'element {name} {len(data)}')
        lines += [f'property {names[t]} {field}' for field, t in zip(fields, types)]
        packed.append(data.astype(list(zip(fields, types)), copy=False))
    lines.append('end_header')
    header = ('\n'.join(lines) + '\n').encode('ascii')
    staged = os.path.join(os.path.dirname(path), f".ply-{uuid4().hex}.tmp")
    fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(header)
            for data in packed:
                data.tofile(file)
        if create_only:
            os.link(staged, path)
        else:
            os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def read_ply(path):
    def refuse(what, expected, line):
        raise ValueError(f"{path}: {what} must be {expected}, got {line[:80]!r}")

    types = {**PLY_TYPES, **{np.dtype(dtype).name: dtype for dtype in PLY_TYPES.values()}}
    max_header_line = 4096
    elements = []
    with open(path, 'rb') as file:
        line = file.readline(max_header_line)
        if line != b'ply\n':
            refuse("first line", b'ply\n', line)
        line = file.readline(max_header_line)
        if line != b'format binary_little_endian 1.0\n':
            refuse("format line", b'format binary_little_endian 1.0\n', line)
        while True:
            line = file.readline(max_header_line)
            words = line.decode('ascii', 'replace').split()
            if words == ['end_header']:
                break
            if words[:1] in (['comment'], ['obj_info']):
                continue
            if len(words) == 3 and words[0] == 'element' and words[2].isdigit():
                elements.append((words[1], int(words[2]), []))
            elif len(words) == 3 and words[0] == 'property' and words[1] in types and elements:
                elements[-1][2].append((words[2], types[words[1]]))
            else:
                refuse("header line", "an element or a scalar property", line)
        offset = file.tell()
        out = {}
        for name, count, properties in elements:
            dtype = np.dtype(properties)
            out[name] = np.memmap(file, dtype, 'c', offset, (count,)) if count else np.empty(0, dtype)
            offset += count * dtype.itemsize
    return out
