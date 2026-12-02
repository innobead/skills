#!/usr/bin/env python3
"""Query AWS Bedrock regions serving foundation models and inference profiles."""

import argparse
from collections import defaultdict
import concurrent.futures
import json
import re
import subprocess
import sys

SCOPE_LABELS = {
    "global": "Global",
    "us": "US",
    "eu": "EU",
    "apac": "APAC",
    "in": "IN",
    "jp": "JP",
    "au": "AU",
    "ca": "CA",
    "uk": "UK",
    "sa": "SA",
    "me": "ME",
    "af": "AF",
    "us-gov": "US-Gov",
}


def run_aws_json(args: list[str]) -> tuple[dict | list | None, str | None]:
    """Run an AWS CLI command and return parsed JSON or an error string."""
    proc = subprocess.run(["aws", *args, "--output", "json"], capture_output=True, text=True)
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit {proc.returncode}"
        return None, err
    return json.loads(proc.stdout or "{}"), None


def discover_regions() -> list[str]:
    """Discover all enabled AWS regions in the current account."""
    data, err = run_aws_json(["ec2", "describe-regions", "--region", "us-east-1", "--query", "Regions[].RegionName"])
    if err or not isinstance(data, list):
        raise RuntimeError(f"Failed to discover AWS regions: {err or 'unexpected output'}")
    return sorted(data)


def normalize(text: str) -> tuple[str, str]:
    """Return lowercase and separator-normalized forms for substring matching."""
    low = (text or "").lower()
    hyphenated = re.sub(r"[\s_]+", "-", low)
    return low, hyphenated


def matches_queries(queries: list[str], *candidates: str) -> bool:
    """Return True if any query matches any candidate string (or all match if queries is empty)."""
    if not queries:
        return True
    norm_candidates = [normalize(c) for c in candidates if c]
    for q in queries:
        q_low, q_hyph = normalize(q)
        for c_low, c_hyph in norm_candidates:
            if q_low in c_low or q_hyph in c_hyph:
                return True
    return False


def split_profile_id(profile_id: str) -> tuple[str, str]:
    """Split an inference profile ID into (scope, base_model_id)."""
    parts = profile_id.split(".", 1)
    if len(parts) == 2 and parts[0].lower() in SCOPE_LABELS:
        return parts[0].lower(), parts[1]
    return "other", profile_id


def strip_scope_from_name(name: str, scope: str) -> str:
    """Remove leading scope label (e.g. 'Global ', 'US ') from a profile name."""
    label = SCOPE_LABELS.get(scope, "")
    if label and name.lower().startswith(label.lower() + " "):
        return name[len(label) + 1 :].strip()
    return name


def fetch_region(region: str, profiles_only: bool) -> tuple[str, dict]:
    """Fetch system-defined inference profiles and optionally foundation models for one region."""
    out: dict = {"profiles": [], "models": [], "errors": []}

    pdata, perr = run_aws_json([
        "bedrock",
        "list-inference-profiles",
        "--region",
        region,
        "--type-equals",
        "SYSTEM_DEFINED",
    ])
    if perr:
        out["errors"].append(f"list-inference-profiles: {perr}")
    elif isinstance(pdata, dict):
        out["profiles"] = pdata.get("inferenceProfileSummaries", [])

    if not profiles_only:
        mdata, merr = run_aws_json(["bedrock", "list-foundation-models", "--region", region])
        if merr:
            out["errors"].append(f"list-foundation-models: {merr}")
        elif isinstance(mdata, dict):
            out["models"] = mdata.get("modelSummaries", [])

    return region, out


def inspect_profile(profile_id: str, region: str) -> tuple[dict | None, str | None]:
    """Fetch full details for a single inference profile."""
    data, err = run_aws_json([
        "bedrock",
        "get-inference-profile",
        "--region",
        region,
        "--inference-profile-identifier",
        profile_id,
    ])
    if err or not isinstance(data, dict):
        return None, err or "unexpected output"
    return data, None


def aggregate_results(
    region_results: dict[str, dict],
    queries: list[str],
    global_only: bool,
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Aggregate per-region profiles and foundation models keyed by base model ID."""
    grouped: dict[str, dict] = {}
    errors: dict[str, list[str]] = {}

    def ensure_entry(base_id: str) -> dict:
        if base_id not in grouped:
            grouped[base_id] = {
                "base_model_id": base_id,
                "display_name": None,
                "foundation_regions": set(),
                "foundation_status": None,
                "profiles": defaultdict(lambda: {"scope": "", "status": "", "name": "", "regions": set()}),
            }
        return grouped[base_id]

    for region, res in sorted(region_results.items()):
        if res["errors"]:
            errors[region] = res["errors"]

        for p in res["profiles"]:
            pid = p.get("inferenceProfileId", "")
            pname = p.get("inferenceProfileName", "")
            scope, base_id = split_profile_id(pid)
            if global_only and scope != "global":
                continue
            if not matches_queries(queries, pid, pname, base_id):
                continue
            entry = ensure_entry(base_id)
            if not entry["display_name"]:
                entry["display_name"] = strip_scope_from_name(pname, scope)
            p_info = entry["profiles"][pid]
            p_info["scope"] = scope
            p_info["status"] = p.get("status", "")
            p_info["name"] = pname
            p_info["regions"].add(region)

        if not global_only:
            for m in res["models"]:
                mid = m.get("modelId", "")
                mname = m.get("modelName", "")
                provider = m.get("providerName", "")
                if not matches_queries(queries, mid, mname, provider):
                    continue
                entry = ensure_entry(mid)
                if mname:
                    entry["display_name"] = mname
                entry["foundation_regions"].add(region)
                entry["foundation_status"] = m.get("modelLifecycle", {}).get("status")

    return grouped, errors


def scope_sort_key(item: tuple[str, dict]) -> tuple[int, str]:
    """Sort Global profiles first, then US, then alphabetically."""
    pid, info = item
    order = {"global": 0, "us": 1, "eu": 2, "apac": 3, "in": 4}
    return order.get(info["scope"], 99), pid


def format_regions(regions: set[str], all_regions: list[str]) -> tuple[str, bool]:
    """Format a region set as 'all N enabled regions' or a sorted comma-separated list."""
    if len(all_regions) > 1 and len(regions) == len(all_regions):
        return f"all {len(all_regions)} enabled regions", True
    return ", ".join(f"`{r}`" for r in sorted(regions)), False


def print_list_output(
    grouped: dict[str, dict],
    queried_regions: list[str],
    inspect_data: dict | None,
    global_only: bool,
) -> None:
    """Print results in a clean bulleted markdown list format."""
    used_all_regions = False

    if inspect_data:
        print(f"- **Inspected Profile:** `{inspect_data.get('inferenceProfileId')}` (`{inspect_data.get('status')}`)")
        if inspect_data.get("description"):
            print(f"  - **Description:** {inspect_data['description']}")
        models = inspect_data.get("models") or []
        if models:
            arns = ", ".join(f"`{m.get('modelArn')}`" for m in models if m.get("modelArn"))
            print(f"  - **Destination ARNs:** {arns}")
        if grouped:
            print()

    if not grouped and not inspect_data:
        print("No matching Bedrock models or inference profiles found.")
        return

    for base_id in sorted(grouped):
        entry = grouped[base_id]
        title = entry["display_name"] or base_id
        print(f"- **{title}** (`{base_id}`)")

        if entry["profiles"]:
            for pid, p_info in sorted(entry["profiles"].items(), key=scope_sort_key):
                label = SCOPE_LABELS.get(p_info["scope"], p_info["scope"].upper())
                reg_str, is_all = format_regions(p_info["regions"], queried_regions)
                used_all_regions = used_all_regions or is_all
                print(f"  - **{label}:** `{pid}` — {reg_str}")
        elif not global_only and entry["foundation_regions"]:
            reg_str, is_all = format_regions(entry["foundation_regions"], queried_regions)
            used_all_regions = used_all_regions or is_all
            print(f"  - **Foundation model (no inference profile):** {reg_str}")

    if used_all_regions:
        all_str = ", ".join(f"`{r}`" for r in queried_regions)
        print(f"\n**All {len(queried_regions)} queried regions:** {all_str}")


def build_json_output(
    grouped: dict[str, dict],
    queried_regions: list[str],
    inspect_data: dict | None,
    errors: dict[str, list[str]],
) -> dict:
    """Convert aggregated results into JSON-serializable structure."""
    models_out = {}
    for base_id in sorted(grouped):
        entry = grouped[base_id]
        models_out[base_id] = {
            "display_name": entry["display_name"],
            "foundation_regions": sorted(entry["foundation_regions"]),
            "foundation_status": entry["foundation_status"],
            "profiles": {
                pid: {
                    "scope": p_info["scope"],
                    "name": p_info["name"],
                    "status": p_info["status"],
                    "regions": sorted(p_info["regions"]),
                }
                for pid, p_info in sorted(entry["profiles"].items(), key=scope_sort_key)
            },
        }
    return {
        "queried_regions": queried_regions,
        "models": models_out,
        "inspect": inspect_data,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query which AWS Bedrock regions serve foundation models and inference profiles."
    )
    parser.add_argument(
        "queries",
        nargs="*",
        help="Case-insensitive substring filters (e.g. sol 'ergo 1.0' 'kimi k3.1'). Omit to list all.",
    )
    parser.add_argument(
        "--regions",
        help="Comma-separated AWS regions to query. Defaults to all enabled regions in the account.",
    )
    parser.add_argument(
        "--global-only",
        action="store_true",
        help="Only show global.* inference profiles.",
    )
    parser.add_argument(
        "--profiles-only",
        action="store_true",
        help="Skip list-foundation-models (faster when only checking inference profiles).",
    )
    parser.add_argument(
        "--inspect",
        metavar="PROFILE_ID",
        help="Inspect a specific inference profile ID or ARN via get-inference-profile.",
    )
    parser.add_argument(
        "--inspect-region",
        default="us-east-1",
        help="Source region to use for --inspect (default: us-east-1).",
    )
    parser.add_argument(
        "--format",
        choices=["list", "json"],
        default="list",
        help="Output format (default: list).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Parallel worker threads for AWS CLI calls (default: 10).",
    )
    args = parser.parse_args()

    inspect_data = None
    if args.inspect:
        inspect_data, err = inspect_profile(args.inspect, args.inspect_region)
        if err:
            print(f"Error inspecting {args.inspect} in {args.inspect_region}: {err}", file=sys.stderr)
            return 1
        if not args.queries and not args.regions:
            if args.format == "json":
                print(json.dumps({"inspect": inspect_data}, indent=2))
            else:
                print_list_output({}, [], inspect_data, args.global_only)
            return 0

    try:
        regions = (
            sorted({r.strip() for r in args.regions.split(",") if r.strip()})
            if args.regions
            else discover_regions()
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        region_results = dict(pool.map(lambda r: fetch_region(r, args.profiles_only), regions))

    grouped, errors = aggregate_results(region_results, args.queries, args.global_only)

    if args.format == "json":
        print(json.dumps(build_json_output(grouped, regions, inspect_data, errors), indent=2))
    else:
        print_list_output(grouped, regions, inspect_data, args.global_only)
        for r, errs in sorted(errors.items()):
            for e in errs:
                print(f"[{r}] {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
