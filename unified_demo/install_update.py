"""Entrypoint for the executable FIELD-MIND update archive."""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def install(archive, root, preview=False):
    root = root.resolve()
    if not (root / "reasoning_core").is_dir() or not (root / "unified_demo").is_dir():
        raise SystemExit("Select the existing FIELD_MIND---NEW root containing reasoning_core and unified_demo.")
    changes = []
    with ZipFile(archive) as bundle:
        if bundle.testzip():
            raise SystemExit("Damaged archive. Copy it again.")
        for item in bundle.namelist():
            if not item.startswith("files/"):
                continue
            name = Path(item[6:])
            dest = root / name
            if not name.parts or name.is_absolute() or ".." in name.parts or dest.resolve() != dest:
                raise SystemExit(f"Unsafe or linked destination: {dest}")
            if dest.exists():
                if dest.read_bytes() == bundle.read(item):
                    continue
                if name.suffix not in (".py", ".css", ".js", ".html"):
                    print("KEEP", name)
                    continue
            changes.append((item, name, dest))
            print("UPDATE" if dest.exists() else "ADD", name)
        if not changes or preview:
            print(f"{len(changes)} changes, no files written.")
            return
        backup = Path(tempfile.mkdtemp(prefix="FieldMind-backup-", dir=root.parent))
        print("Backup:", backup, flush=True)
        for _, name, dest in changes:
            if dest.exists():
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, backup / name)
        (backup / "added-files.txt").write_text(
            "".join(str(name) + "\n" for _, name, dest in changes if not dest.exists()), encoding="utf8")
        for item, _, dest in changes:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                out.write(bundle.read(item))
            if dest.exists():
                shutil.copymode(dest, out.name)
            os.replace(out.name, dest)
        print(f"Installed {len(changes)} files. Run python3 jetson_preflight.py --require-gguf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    install(sys.argv[0], args.root, args.preview)
