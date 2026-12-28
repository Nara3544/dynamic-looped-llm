"""Extract attributed, accepted philosophy Q/A pairs from a local Posts.xml dump."""

import argparse
import html
import json
import re
from pathlib import Path
from xml.etree.ElementTree import iterparse

BASE = "https://philosophy.stackexchange.com"


def posts(path, kind):
    for _, element in iterparse(path):
        if element.tag == "row" and element.get("PostTypeId") == kind:
            yield dict(element.attrib)
        element.clear()


def clean(text):
    return " ".join(html.unescape(re.sub("<[^>]*>", " ", text)).split())


def extract(path):
    questions = {
        q["AcceptedAnswerId"]: q
        for q in posts(path, "1")
        if q.get("AcceptedAnswerId") and int(q["Score"]) >= 1
    }
    for answer in posts(path, "2"):
        q = questions.get(answer["Id"])
        if not q or int(answer["Score"]) < 3:
            continue
        if any(
            p.get("ContentLicense") != "CC BY-SA 4.0" or not p.get("OwnerUserId")
            for p in (q, answer)
        ):
            continue
        yield {
            "language": "en",
            "license": "CC-BY-SA-4.0",
            "source": BASE + "/a/" + answer["Id"],
            "attribution": [
                {
                    "post": BASE + "/posts/" + p["Id"] + "/revisions",
                    "user": BASE + "/users/" + p["OwnerUserId"],
                }
                for p in (q, answer)
            ],
            "prompt": clean(q["Title"] + " " + q["Body"]),
            "response": clean(answer["Body"]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("posts", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x") as f:
        for row in extract(a.posts):
            print(json.dumps(row), file=f)
