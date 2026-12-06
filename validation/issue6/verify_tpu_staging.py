"""Read the v4 target's staging-register count from the pinned Google wheel without loading it."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import struct
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def staging_symbol(image):
    if image[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", image, 18)[0] != 62:
        raise ValueError("Expected a little-endian x86-64 ELF image")
    section_offset = struct.unpack_from("<Q", image, 40)[0]
    stride, count = struct.unpack_from("<HH", image, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", image, section_offset + i*stride) for i in range(count)]
    for section in sections:
        if section[1] != 2:  # SHT_SYMTAB
            continue
        strings = sections[section[6]]
        table = image[strings[4]:strings[4]+strings[5]]
        # Locate the name first so the symbol loop only has to compare integer offsets.
        match = table.find(b"PufferfishTarget26MatrixStagingRegisterCountEv\0")
        if match < 0:
            continue
        index = table.rfind(b"\0", 0, match) + 1
        name = table[index:table.index(b"\0", match)]
        for pos in range(section[4], section[4]+section[5], section[9]):
            string, info, _, shndx, address, size = struct.unpack_from("<IBBHQQ", image, pos)
            if string != index or info & 15 != 2:
                continue
            code_section = sections[shndx]
            offset = code_section[4] + address - code_section[3]
            code = image[offset:offset+size]
            # Accept just a constant return with an optional x86 frame-pointer prologue.
            if code.startswith(b"\x55\x48\x89\xe5") and code.endswith(b"\x5d\xc3"):
                body = code[4:-2]
            elif code.endswith(b"\xc3"):
                body = code[:-1]
            else:
                raise ValueError(f"Unexpected return sequence: {code.hex()}")
            if len(body) != 5 or body[0] != 0xb8:
                raise ValueError(f"Expected mov eax, imm32: {code.hex()}")
            return dict(symbol=name.decode(), file_offset=hex(offset), function_bytes=code.hex(),
                        compiler_staging_register_count=int.from_bytes(body[1:], "little"))
    raise ValueError("Missing Pufferfish staging-count symbol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    ref = json.loads((ROOT/"calibration/parameter_source_audit.json").read_bytes())["sources"]["tpu_v4_libtpu_0040"]
    with args.wheel.open("rb") as packed:
        digest = hashlib.file_digest(packed, "sha256").hexdigest()
        if digest != ref["wheel_sha256"]:
            raise ValueError("Wheel SHA-256 differs from the pinned PyPI release")
        with ZipFile(packed) as archive, archive.open("libtpu/libtpu.so") as so, tempfile.TemporaryFile() as file:
            shutil.copyfileobj(so, file)
            file.flush()
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as image:
                print(json.dumps(dict(wheel_sha256=digest, **staging_symbol(image)), indent=2))
