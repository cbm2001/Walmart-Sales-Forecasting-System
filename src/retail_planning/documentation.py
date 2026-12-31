"""Keep all human-facing project documentation in a single README."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]


def update_section(key,text):
    path=ROOT/"README.md"
    start,end=f"<!-- section:{key} -->",f"<!-- end:{key} -->"
    replacement=f"{start}\n{text.strip()}\n{end}"
    existing=path.read_text(encoding="utf-8") if path.exists() else "# Retail Planning Workbench\n"
    pattern=re.escape(start)+r"[\s\S]*?"+re.escape(end)
    if re.search(pattern,existing):
        existing=re.sub(pattern,lambda _:replacement,existing)
    else:
        existing+="\n\n"+replacement+"\n"
    path.write_text(existing,encoding="utf-8")
