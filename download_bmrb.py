#!/usr/bin/env python3
"""
Download all BMRB NMR-STAR v3 (.str) files from the Biological Magnetic Resonance Bank.

Usage:
    python download_bmrb.py --output-dir ./bmrb_data
    python download_bmrb.py --output-dir ./bmrb_data --workers 16
    python download_bmrb.py --output-dir ./bmrb_data --entry-ids 15000 15001 15002
"""

import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

# BMRB base URLs
BMRB_FTP_BASE = "https://bmrb.io/ftp/pub/bmrb/entry_directories"
BMRB_API_URL = "https://api.bmrb.io/v2/list_entries"


def get_all_entry_ids():
    """Fetch all available BMRB entry IDs from the API."""
    print("Fetching list of all BMRB entries...")
    try:
        response = requests.get(BMRB_API_URL, timeout=60)
        response.raise_for_status()
        entries = response.json()
        # Filter to only numeric IDs (metabolomics entries have different format)
        entry_ids = [int(e) for e in entries if e.isdigit()]
        return sorted(entry_ids)
    except requests.RequestException as e:
        print(f"Error fetching entry list: {e}")
        print("Trying alternative method (scraping directory listing)...")
        return get_entry_ids_from_directory()


def get_entry_ids_from_directory():
    """Alternative: scrape entry IDs from the FTP directory listing."""
    try:
        response = requests.get(BMRB_FTP_BASE, timeout=60)
        response.raise_for_status()
        # Extract bmrXXXXX patterns from the HTML
        pattern = r"bmr(\d+)"
        ids = set(int(m) for m in re.findall(pattern, response.text))
        return sorted(ids)
    except requests.RequestException as e:
        raise RuntimeError(f"Could not fetch entry list: {e}")


def download_entry(entry_id, output_dir, retries=3):
    """
    Download a single BMRB entry file.

    Returns: (entry_id, success, message)
    """
    filename = f"bmr{entry_id}_3.str"
    output_path = os.path.join(output_dir, filename)

    # Skip if already exists
    if os.path.exists(output_path):
        return (entry_id, True, "skipped (exists)")

    url = f"{BMRB_FTP_BASE}/bmr{entry_id}/{filename}"

    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 404:
                return (entry_id, False, "not found (404)")
            response.raise_for_status()

            # Write to file
            with open(output_path, "wb") as f:
                f.write(response.content)

            return (entry_id, True, "downloaded")

        except requests.RequestException as e:
            if attempt < retries - 1:
                time.sleep(1 * (attempt + 1))  # Backoff
                continue
            return (entry_id, False, f"error: {str(e)[:50]}")

    return (entry_id, False, "max retries exceeded")


def main():
    parser = argparse.ArgumentParser(
        description="Download BMRB NMR-STAR v3 files", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--output-dir", "-o", required=True, help="Directory to save downloaded files")
    parser.add_argument("--workers", "-w", type=int, default=8, help="Number of parallel download workers")
    parser.add_argument(
        "--entry-ids", nargs="+", type=int, default=None, help="Specific entry IDs to download (default: all)"
    )
    parser.add_argument("--min-id", type=int, default=None, help="Minimum entry ID to download")
    parser.add_argument("--max-id", type=int, default=None, help="Maximum entry ID to download")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get entry IDs
    if args.entry_ids:
        entry_ids = args.entry_ids
    else:
        entry_ids = get_all_entry_ids()

        # Apply filters
        if args.min_id is not None:
            entry_ids = [e for e in entry_ids if e >= args.min_id]
        if args.max_id is not None:
            entry_ids = [e for e in entry_ids if e <= args.max_id]

    print(f"Found {len(entry_ids)} entries to process")
    print(f"Output directory: {args.output_dir}")
    print(f"Using {args.workers} parallel workers")
    print()

    # Track statistics
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}
    failed_entries = []

    # Download with progress bar
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_entry, entry_id, args.output_dir): entry_id for entry_id in entry_ids}

        with tqdm(total=len(entry_ids), desc="Downloading", unit="file") as pbar:
            for future in as_completed(futures):
                entry_id, success, message = future.result()

                if success:
                    if "skipped" in message:
                        stats["skipped"] += 1
                    else:
                        stats["downloaded"] += 1
                else:
                    stats["failed"] += 1
                    if "not found" not in message:
                        failed_entries.append((entry_id, message))

                pbar.set_postfix(downloaded=stats["downloaded"], skipped=stats["skipped"], failed=stats["failed"])
                pbar.update(1)

    # Summary
    print()
    print("=" * 50)
    print("Download Summary")
    print("=" * 50)
    print(f"  Downloaded: {stats['downloaded']}")
    print(f"  Skipped (already exist): {stats['skipped']}")
    print(f"  Failed/Not found: {stats['failed']}")
    print(f"  Total processed: {sum(stats.values())}")

    if failed_entries:
        print()
        print("Failed entries (excluding 404s):")
        for entry_id, message in failed_entries[:20]:
            print(f"  bmr{entry_id}: {message}")
        if len(failed_entries) > 20:
            print(f"  ... and {len(failed_entries) - 20} more")


if __name__ == "__main__":
    main()
