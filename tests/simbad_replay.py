"""Answer SIMBAD's queries from recorded responses, so that the tests and the
tutorial notebooks that look objects up in SIMBAD do not depend on SIMBAD
being up.

Only requests to SIMBAD's mirrors (hosts simbad.*) are answered, below
astroquery and pyvo, which run as they do against SIMBAD; requests that are
not recorded (for example, from another version of astroquery or pyvo) go to
SIMBAD. Every other request, such as those to the unreachable or failing
local "mirrors" of the mirror-fallback tests, goes where it is sent.

GALPY_TEST_SIMBAD selects the mode: replay (the default), live (query SIMBAD)
or record (query SIMBAD and add its responses to the recording).
"""

import io
import json
import os
import re
from urllib.parse import parse_qsl, urlsplit

RESPONSES = os.path.join(os.path.dirname(__file__), "simbad_responses.json")
MODES = ("replay", "live", "record")
# Requests that were not recorded, which went to SIMBAD
missed = []


def mode():
    out = os.environ.get("GALPY_TEST_SIMBAD", "replay")
    if out not in MODES:
        raise ValueError(f"GALPY_TEST_SIMBAD={out} is not one of {MODES}")
    return out


def _sorted_columns(query):
    # astroquery orders the columns that a query selects as a set does, which
    # changes from process to process (hash randomization)
    match = re.fullmatch(
        r"(SELECT\s+(?:DISTINCT\s+)?(?:TOP\s+\d+\s+)?)(.*?)(\s+FROM\s.*)", query, re.S
    )
    if match is None:
        return query
    head, columns, tail = match.groups()
    split, depth, start = [], 0, 0
    for ii, char in enumerate(columns):
        depth += (char == "(") - (char == ")")
        if char == "," and depth == 0:
            split.append(columns[start:ii].strip())
            start = ii + 1
    split.append(columns[start:].strip())
    return head + ", ".join(sorted(split)) + tail


def _key(request):
    # The same request to any mirror, with its parameters in any order
    url = urlsplit(request.url)
    body = request.body or ""
    if isinstance(body, bytes):
        body = body.decode()
    params = sorted(
        (name, _sorted_columns(value) if name == "QUERY" else value)
        for name, value in parse_qsl(url.query) + parse_qsl(body)
    )
    return json.dumps([request.method, url.path, params])


def _load():
    if not os.path.exists(RESPONSES):
        return {}
    with open(RESPONSES) as f:
        return json.load(f)


def _save(responses):
    # Sorted keys: the same responses give the same file
    with open(RESPONSES, "w") as f:
        json.dump(responses, f, indent=1, sort_keys=True)
        f.write("\n")


def install():
    """Answer SIMBAD's queries as GALPY_TEST_SIMBAD says; returns a function
    that undoes this."""
    try:
        import requests.adapters
        import urllib3
    except ImportError:  # nothing queries SIMBAD without them
        return lambda: None
    if mode() == "live":
        return lambda: None

    send = requests.adapters.HTTPAdapter.send
    responses = _load()

    def response(adapter, request, status, reason, headers, body):
        raw = urllib3.HTTPResponse(
            body=io.BytesIO(body),
            headers=headers,
            status=status,
            reason=reason,
            preload_content=False,
            request_method=request.method,
            request_url=request.url,
        )
        return adapter.build_response(request, raw)

    def simbad_send(self, request, **kwargs):
        if not (urlsplit(request.url).hostname or "").startswith("simbad."):
            return send(self, request, **kwargs)
        key = _key(request)
        if mode() == "replay" and key in responses:
            recorded = responses[key]
            return response(
                self,
                request,
                recorded["status"],
                recorded["reason"],
                {"Content-Type": recorded["content_type"]},
                recorded["body"].encode(),
            )
        if mode() == "replay":
            missed.append(key)
            return send(self, request, **kwargs)
        out = send(self, request, **kwargs)
        # Record SIMBAD's response (decoded), then hand on a copy of it
        body = out.content
        if out.status_code == 200:
            # Added to the file as it is now, which other processes (such as
            # notebook kernels) may also be recording to
            recorded = _load()
            recorded[key] = {
                "status": out.status_code,
                "reason": out.reason,
                "content_type": out.headers.get("Content-Type", ""),
                "body": body.decode(),
            }
            _save(recorded)
        return response(
            self,
            request,
            out.status_code,
            out.reason,
            {"Content-Type": out.headers.get("Content-Type", "")},
            body,
        )

    requests.adapters.HTTPAdapter.send = simbad_send

    def uninstall():
        requests.adapters.HTTPAdapter.send = send

    return uninstall
