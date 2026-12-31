#!/usr/bin/env python3
"""
Upload a signed Android App Bundle (.aab) for `com.scsonic.multihotasr` to
Google Play using the Android Publisher API v3 service account JSON.

Usage:
  python3 scripts/upload_to_google_play.py \
    --aab android/sample-app/build/outputs/bundle/release/sample-app-release.aab \
    --package com.scsonic.multihotasr \
    --track internal \
    --sa-json /Users/scsonic/Documents/scsonic-play-publisher-0b35ea8e007b.json
"""

import argparse
import socket
import sys
from pathlib import Path

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/androidpublisher"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--aab",
        default="android/sample-app/build/outputs/bundle/release/sample-app-release.aab",
        help="Path to signed release .aab",
    )
    parser.add_argument("--package", default="com.scsonic.nemotronasr")
    parser.add_argument("--track", default="internal", choices=["internal", "alpha", "beta", "production"])
    parser.add_argument(
        "--sa-json",
        default="/Users/scsonic/Documents/scsonic-play-publisher-0b35ea8e007b.json",
        help="Path to Google Play service account JSON",
    )
    parser.add_argument("--release-status", default="draft", choices=["draft", "completed"])
    args = parser.parse_args()

    aab_path = Path(args.aab)
    if not aab_path.is_file():
        print(f"ERROR: AAB file not found: {aab_path}", file=sys.stderr)
        sys.exit(2)

    # Allow up to 10 minutes for Google Play server-side AAB validation on the final chunk.
    socket.setdefaulttimeout(600)
    creds = service_account.Credentials.from_service_account_file(args.sa_json, scopes=SCOPES)
    service = build("androidpublisher", "v3", credentials=creds, cache_discovery=False)

    print(f"Authenticated as: {creds.service_account_email}")
    print(f"Target package:   {args.package}")
    print(f"AAB file:         {aab_path} ({aab_path.stat().st_size / 1e6:.1f} MB)")

    try:
        edit = service.edits().insert(body={}, packageName=args.package).execute()
        edit_id = edit["id"]
        print(f"Created Play edit: {edit_id}")

        media = MediaFileUpload(
            str(aab_path),
            mimetype="application/octet-stream",
            chunksize=10 * 1024 * 1024,
            resumable=True,
        )
        req = service.edits().bundles().upload(
            packageName=args.package,
            editId=edit_id,
            media_body=media,
        )
        resp = None
        while resp is None:
            status, resp = req.next_chunk()
            if status:
                print(f"  Upload progress: {int(status.progress() * 100)}%", flush=True)

        version_code = resp["versionCode"]
        print(f"Uploaded bundle! versionCode={version_code}")

        service.edits().tracks().update(
            packageName=args.package,
            editId=edit_id,
            track=args.track,
            body={
                "track": args.track,
                "releases": [
                    {
                        "name": f"v1.0.0 ({version_code})",
                        "versionCodes": [str(version_code)],
                        "status": args.release_status,
                    }
                ],
            },
        ).execute()

        commit = service.edits().commit(packageName=args.package, editId=edit_id).execute()
        print(f"SUCCESS! Committed edit {commit['id']} to track '{args.track}' ({args.release_status}).")
    except HttpError as e:
        print(f"Google Play API error (HTTP {e.resp.status}): {e}", file=sys.stderr)
        if e.resp.status == 404:
            print(
                "\nNOTE: Google Play Developer API cannot create a brand-new app package from scratch.\n"
                f"Please create '{args.package}' once in Google Play Console web UI and upload the first AAB,\n"
                "or grant the service account access to that app, then re-run this script.",
                file=sys.stderr,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
