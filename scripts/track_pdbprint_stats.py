import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from bs4 import BeautifulSoup
import requests

URL = "https://cxtoolshed.rbvi.ucsf.edu/apps/chimeraxpdbprint"
ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "metrics"
CSV_PATH = METRICS_DIR / "downloads_history.csv"
LATEST_PATH = METRICS_DIR / "latest.json"

VERSION_PATTERNS = [
    r"\b(?:Version|Release|v)\s*[:#]?\s*(\d+\.\d+(?:\.\d+)?(?:[a-zA-Z0-9._-]*))\b",
    r"ChimeraX-PDBPrint[-_\s]+v?(\d+\.\d+(?:\.\d+)?(?:[a-zA-Z0-9._-]*))",
]


def fetch_html(url: str, retries: int = 3) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; PDBPrintStatsBot/1.0; +https://github.com/feifei00/pdbprint)"
    }
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"抓取失败（已重试 {retries} 次）: {last_err}")


def parse_stats(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    text = " ".join(soup.get_text(" ", strip=True).split())

    dl_match = re.search(r"\b(\d[\d,]*)\s+downloads?\b", text, flags=re.IGNORECASE)
    if not dl_match:
        raise ValueError("未在页面中找到下载量字段，请检查是否需要渲染 JS 或页面结构已变更。")
    total_downloads = int(dl_match.group(1).replace(",", ""))

    # 尝试从 Release History / 版本文本中提取版本号（去重保序）
    versions = []
    for pat in VERSION_PATTERNS:
        for m in re.finditer(pat, text):
            v = m.group(1).strip()
            if v and v not in versions:
                versions.append(v)

    # 额外检查链接/表格中类似 0.1.0 / 1.0.0 的版本项
    for el in soup.select("a, li, td, span, h2, h3, h4"):
        t = " ".join(el.get_text(" ", strip=True).split())
        if re.fullmatch(r"v?\d+\.\d+(?:\.\d+)?(?:[a-zA-Z0-9._-]*)", t):
            v = t.lstrip("v")
            if v not in versions:
                versions.append(v)

    latest_version = versions[0] if versions else ""
    return {
        "total_downloads": total_downloads,
        "latest_version": latest_version,
        "versions_seen": "|".join(versions[:10]),
    }


def load_last_row(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    html = fetch_html(URL)
    parsed = parse_stats(html)

    prev = load_last_row(CSV_PATH)
    prev_total = int(prev["total_downloads"]) if prev and prev.get("total_downloads") else None
    prev_version = prev.get("latest_version", "") if prev else ""

    delta_downloads = 0 if prev_total is None else parsed["total_downloads"] - prev_total
    version_changed = bool(prev and parsed["latest_version"] and parsed["latest_version"] != prev_version)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "timestamp_utc": now_utc,
        "total_downloads": parsed["total_downloads"],
        "delta_downloads": delta_downloads,
        "latest_version": parsed["latest_version"],
        "version_changed": str(version_changed).lower(),
        "versions_seen": parsed["versions_seen"],
    }

    fieldnames = [
        "timestamp_utc",
        "total_downloads",
        "delta_downloads",
        "latest_version",
        "version_changed",
        "versions_seen",
    ]
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    latest_payload = {
        "url": URL,
        "updated_utc": now_utc,
        "total_downloads": parsed["total_downloads"],
        "delta_downloads": delta_downloads,
        "latest_version": parsed["latest_version"],
        "version_changed": version_changed,
        "versions_seen": parsed["versions_seen"].split("|") if parsed["versions_seen"] else [],
    }
    LATEST_PATH.write_text(json.dumps(latest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{now_utc}] total={parsed['total_downloads']} "
        f"(delta={delta_downloads:+d}), version={parsed['latest_version'] or 'N/A'}, "
        f"version_changed={version_changed}"
    )


if __name__ == "__main__":
    main()
