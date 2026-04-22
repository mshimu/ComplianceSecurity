####################################################################################
# Extraction of AWS Rules
####################################################################################

import requests
from bs4 import BeautifulSoup
import re
import json
import time
import os
from urllib.parse import urljoin

BASE_URL = "https://docs.aws.amazon.com/config/latest/developerguide/"
INDEX_URL = urljoin(BASE_URL, "managed-rules-by-aws-config.html")
HEADERS = {"User-Agent": "Mozilla/5.0"}

OUTPUT_DIR = "Database/CyberSecurity/processed"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "aws_rules_full.json")

def fetch_soup(url: str) -> BeautifulSoup:
    res = requests.get(url, headers=HEADERS, timeout=30)
    res.raise_for_status()
    return BeautifulSoup(res.text, "html.parser")


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_lines(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        line = normalize_ws(line)
        if line:
            lines.append(line)
    return lines


def is_rule_name(text: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", text.strip().lower()))


def get_main_content(soup: BeautifulSoup):
    """
    AWS docs usually keep the main article inside <main>.
    Fallback to body if needed.
    """
    main = soup.find("main")
    if main:
        return main
    return soup.body if soup.body else soup


def extract_rule_links() -> list[dict]:
    soup = fetch_soup(INDEX_URL)
    main = get_main_content(soup)

    rules = []
    seen = set()

    for a in main.find_all("a", href=True):
        text = normalize_ws(a.get_text(" ", strip=True)).lower()
        href = a["href"].strip()

        if not is_rule_name(text):
            continue
        if not href.endswith(".html"):
            continue

        full_url = urljoin(BASE_URL, href)
        if text not in seen:
            seen.add(text)
            rules.append({
                "rule_name": text,
                "url": full_url
            })

    rules.sort(key=lambda x: x["rule_name"])
    return rules


def get_main_lines_and_text(soup: BeautifulSoup):
    main = get_main_content(soup)

    # Remove scripts/styles/nav-ish junk inside main if present
    for tag in main.find_all(["script", "style", "noscript"]):
        tag.decompose()

    text = main.get_text("\n", strip=True)
    lines = clean_lines(text)
    return lines, "\n".join(lines)


def extract_h1_rule_name(soup: BeautifulSoup, fallback: str) -> str:
    main = get_main_content(soup)
    h1 = main.find("h1")
    if h1:
        return normalize_ws(h1.get_text(" ", strip=True)).lower()
    return fallback.lower()


def extract_description(main, rule_name: str) -> str:
    """
    Take the first meaningful text block after h1, but stop before Note/Identifier/etc.
    """
    h1 = main.find("h1")
    if not h1:
        return ""

    parts = []
    for sib in h1.next_siblings:
        if getattr(sib, "name", None) in {"h2", "h3", "h4", "h5", "h6"}:
            break

        text = ""
        if isinstance(sib, str):
            text = normalize_ws(sib)
        else:
            text = normalize_ws(sib.get_text(" ", strip=True))

        if not text:
            continue

        # Stop before structured sections
        if text.startswith("Note") or text.startswith("Identifier:") or text.startswith("Trigger type:") \
           or text.startswith("AWS Region:") or text.startswith("Parameters:") \
           or text == "AWS CloudFormation template":
            break

        # Avoid re-adding the title if present
        if text.lower() == rule_name.lower():
            continue

        parts.append(text)

        # Description is usually one paragraph; keep only first meaningful block
        if parts:
            break

    return normalize_ws(" ".join(parts))


def extract_labeled_value(text: str, label: str) -> str:
    """
    Extract one field from the full main-content text.
    Example:
      Identifier: ACCOUNT_PART_OF_ORGANIZATIONS
    """
    pattern = rf"{re.escape(label)}:\s*(.+?)(?=\n[A-Z][A-Za-z ]+?:|\n## |\n[A-Z][A-Za-z0-9 _-]+\n|$)"
    m = re.search(pattern, text, flags=re.DOTALL)
    if not m:
        return ""

    value = normalize_ws(m.group(1))

    # Trim obvious bleed
    bleed_markers = [
        "Parameters:",
        "AWS CloudFormation template",
        "Javascript is disabled",
        "Document Conventions",
        "Did this page help you?"
    ]
    for marker in bleed_markers:
        if marker in value:
            value = value.split(marker)[0].strip()

    return value


def extract_note(text: str) -> str:
    """
    Optional. Kept separate from description.
    """
    m = re.search(
        r"\bNote\b\s*(.+?)(?=\nIdentifier:|\nTrigger type:|\nAWS Region:|\nParameters:|$)",
        text,
        flags=re.DOTALL
    )
    if not m:
        return ""
    return normalize_ws(m.group(1))


def extract_parameter_block(text: str) -> str:
    """
    Get only the Parameters section content, and stop before CloudFormation/footer.
    """
    stop_markers = [
        "AWS CloudFormation template",
        "Javascript is disabled",
        "Document Conventions",
        "Did this page help you?"
    ]

    m = re.search(r"Parameters:\s*(.+)", text, flags=re.DOTALL)
    if not m:
        return ""

    block = m.group(1)

    # stop at first next section marker
    cut_positions = []
    for marker in stop_markers:
        pos = block.find(marker)
        if pos != -1:
            cut_positions.append(pos)

    if cut_positions:
        block = block[:min(cut_positions)]

    return block.strip()


def parse_parameters_from_block(block: str) -> list[dict]:
    if not block:
        return []

    lines = clean_lines(block)
    params = []
    i = 0

    meta_prefixes = ("Type:", "Default value:", "Allowed values:", "Minimum:", "Maximum:")

    stop_markers = (
        "AWS CloudFormation template",
        "Javascript is disabled",
        "Document Conventions",
        "Did this page help you?"
    )

    while i < len(lines):
        line = lines[i]

        # parameter names are non-meta lines
        if line.startswith(meta_prefixes):
            i += 1
            continue

        # parameter name
        param = {"name": line}
        i += 1
        desc_parts = []

        while i < len(lines):
            nxt = lines[i]

            if any(nxt.startswith(marker) for marker in stop_markers):
                break

            # next parameter begins
            if (
                not nxt.startswith(meta_prefixes)
                and i + 1 < len(lines)
                and lines[i + 1].startswith(meta_prefixes)
            ):
                break

            if nxt.startswith("Type:"):
                param["type"] = normalize_ws(nxt[len("Type:"):])
            elif nxt.startswith("Default value:"):
                param["default_value"] = normalize_ws(nxt[len("Default value:"):])
            elif nxt.startswith("Allowed values:"):
                param["allowed_values"] = normalize_ws(nxt[len("Allowed values:"):])
            elif nxt.startswith("Minimum:"):
                param["minimum"] = normalize_ws(nxt[len("Minimum:"):])
            elif nxt.startswith("Maximum:"):
                param["maximum"] = normalize_ws(nxt[len("Maximum:"):])
            else:
                desc_parts.append(nxt)

            i += 1

        if desc_parts:
            desc = normalize_ws(" ".join(desc_parts))

            # final cleanup in case section title leaked in
            for marker in stop_markers:
                if marker in desc:
                    desc = desc.split(marker)[0].strip()

            param["description"] = desc

        params.append({k: v for k, v in param.items() if v != ""})

    return params


def extract_cloudformation_info(main) -> tuple[str, str]:
    for a in main.find_all("a", href=True):
        label = normalize_ws(a.get_text(" ", strip=True))
        if label == "AWS CloudFormation template":
            return label, urljoin(BASE_URL, a["href"].strip())
    return "", ""


def extract_rule_details(rule: dict) -> dict:
    soup = fetch_soup(rule["url"])
    main = get_main_content(soup)
    lines, main_text = get_main_lines_and_text(soup)

    rule_name = extract_h1_rule_name(soup, rule["rule_name"])
    description = extract_description(main, rule_name)

    # Fallback if first-paragraph extraction fails
    if not description:
        m = re.search(
            rf"{re.escape(rule_name)}\s+(.+?)(?=\nNote\b|\nIdentifier:|\nTrigger type:|\nAWS Region:|\nParameters:|$)",
            main_text,
            flags=re.DOTALL | re.IGNORECASE
        )
        if m:
            description = normalize_ws(m.group(1))

    identifier = extract_labeled_value(main_text, "Identifier")
    trigger_type = extract_labeled_value(main_text, "Trigger type")
    aws_region = extract_labeled_value(main_text, "AWS Region")
    note = extract_note(main_text)
    param_block = extract_parameter_block(main_text)
    parameters = parse_parameters_from_block(param_block)
    cfn_text, cfn_url = extract_cloudformation_info(main)

    return {
        "rule_name": rule_name,
        "identifier": identifier,
        "description": description,
        "trigger_type": trigger_type,
        "aws_region": aws_region,
        "parameters": parameters,
        "note": note,
        "cloudformation_template_text": cfn_text,
        "cloudformation_template_url": cfn_url,
        "source": "aws_config_managed_rules",
        "source_url": rule["url"],
    }


def build_aws_rules_dataset(limit=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Fetching managed rule links...")
    rules = extract_rule_links()
    if limit is not None:
        rules = rules[:limit]
    print(f"Found {len(rules)} rule pages.")

    results = []
    failed = []

    for idx, rule in enumerate(rules, start=1):
        try:
            item = extract_rule_details(rule)
            results.append(item)
            print(f"[{idx}/{len(rules)}] OK   {item['rule_name']}")
        except Exception as e:
            failed.append({
                "rule_name": rule["rule_name"],
                "url": rule["url"],
                "error": str(e),
            })
            print(f"[{idx}/{len(rules)}] FAIL {rule['rule_name']} -> {e}")

        time.sleep(0.2)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} rules to {OUTPUT_FILE}")

if __name__ == "__main__":
    build_aws_rules_dataset()